"""Versioned experiment loop with shared observations and lossless ID selection."""
from __future__ import annotations

import copy
import hashlib
import json

from .actions import MAX_ACTIONS_PER_ROUND, ORDER_INDEX, validate_action
from .agents import ACTION_MENU, _forecast, _load_json_object, mock_role_proposals
from .decision import action_catalog, select_proposal_ids, validate_plan, world_description
from .protocol import action_score, detect_conflicts, first_come, rule_policy
from .simulator import Simulator
from .types import Role


class ModelDecision:
    def __init__(self, client, logger, failure_policy="abort"):
        if failure_policy not in {"abort", "empty"}:
            raise ValueError("unknown decision failure policy")
        self.client = client
        self.logger = logger
        self.failure_policy = failure_policy
        self.failures = 0
        self.calls = 0
        self.corrections = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.latency_ms = 0

    def ask(self, sim, agent, system, payload, parser):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        ]
        for attempt in range(2):
            prompt = json.dumps(messages, ensure_ascii=False)
            response = self.client.chat(messages)
            self.calls += 1
            self.tokens_in += response.tokens_in
            self.tokens_out += response.tokens_out
            self.latency_ms += response.latency_ms
            self.logger.log(
                "message", sim.state.round, agent,
                {"kind": "model_call", "attempt": attempt,
                 "messages": messages, "raw": response.text},
                response.tokens_in, response.tokens_out, response.latency_ms,
                response.model, hashlib.sha256(prompt.encode()).hexdigest()[:16],
            )
            try:
                data = _load_json_object(response.text)
                if not isinstance(data, dict):
                    raise ValueError("response must be a JSON object")
                return parser(data)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                if attempt:
                    self.failures += 1
                    self.logger.log("resolution", sim.state.round, agent, {
                        "kind": "decision_failure", "reason": str(exc),
                        "policy": self.failure_policy, "attempts": 2,
                    })
                    if self.failure_policy == "empty":
                        return []
                    raise ValueError(f"{agent} failed correction: {exc}") from exc
                self.corrections += 1
                messages += [
                    {"role": "assistant", "content": response.text},
                    {"role": "user", "content": f"方案校验失败，请按同一输出结构纠正。具体原因 {exc}"},
                ]
        raise RuntimeError("unreachable")


def catalog_entries(actions):
    return [
        {"id": a.proposal_id, "agent": a.agent, "action": a.action,
         "target": a.target, "mode": a.mode, "amount": a.amount}
        for a in actions
    ]


def feasible_rule_selection(sim, proposals):
    selected = []
    for action in sorted(proposals, key=lambda a: action_score(sim, a), reverse=True):
        if len(selected) < MAX_ACTIONS_PER_ROUND and not validate_plan(sim, selected + [action]):
            selected.append(action)
    return selected


def run_episode(cfg):
    from .runner import EpisodeLogger, metric_row, evaluate_conflicts

    sim = Simulator(cfg.scenario, cfg.seed)
    condition = cfg.condition
    episode_id = f"{cfg.scenario.id}-{condition}-{cfg.seed}"
    logger = EpisodeLogger(
        cfg.out_dir / "log.jsonl", episode_id, condition, cfg.scenario.id,
        cfg.seed, cfg.append_log,
    )
    mock = cfg.model_name == "mock"
    client = getattr(cfg.policy, "client", None)
    model = ModelDecision(client, logger, cfg.decision_failure)
    logger.log("episode_start", payload={
        "protocol_version": "v2", "prompt_template": "c06-v2",
        "scenario_name": cfg.scenario.name, "rounds": cfg.scenario.rounds,
        "mock": mock, "model": cfg.model_name,
        "decision_failure_policy": cfg.decision_failure,
    })
    totals = {"conflicts": 0, "resolved": 0}
    consensus = []

    for rnd in range(1, cfg.scenario.rounds + 1):
        environment = sim.begin_round(rnd)
        world = world_description(sim)
        world["forecast_next2"] = _forecast(cfg.scenario, rnd, cfg.seed)
        logger.log("observation", rnd, "shared", {"world": world})
        catalog = action_catalog(sim) if condition != "R" and not mock else []
        proposals = []
        if condition == "R":
            selected = rule_policy(sim)
            proposals = list(selected)
        elif condition == "S":
            if mock:
                selected = rule_policy(sim)
            else:
                def select_joint(data):
                    actions = select_proposal_ids(data, catalog)
                    errors = validate_plan(sim, actions)
                    if errors:
                        raise ValueError(errors)
                    return actions
                selected = model.ask(
                    sim, "S",
                    "你是全信息防汛决策者。优先生命、关键设施、道路与资源。"
                    "从可执行动作目录中选最多4个ID。返回JSON selected_ids数组，允许空数组。"
                    "选项必须满足联合资源约束。\n" + ACTION_MENU,
                    {"catalog": catalog_entries(catalog), "world": world},
                    select_joint,
                )
            proposals = list(selected)
        else:
            for role in Role:
                if mock:
                    from .agents import build_observation
                    actions = mock_role_proposals(
                        role.value, cfg.scenario, sim,
                        build_observation(cfg.scenario, sim, role.value, cfg.seed),
                        condition,
                    )
                    actions = [a for a in actions if validate_action(cfg.scenario, sim.state, a, sim.reachable).ok]
                else:
                    role_catalog = [a for a in catalog if a.agent == role.value]
                    actions = []
                    if role_catalog:
                        actions = model.ask(
                            sim, role.value,
                            f"你是{role.value}参谋，与其他部门共享全部态势。"
                            "以联合生命安全和设施恢复为目标，提出最多2项本部门动作。"
                            "只选catalog的id字段，禁止用action名称代替ID。"
                            "返回JSON selected_ids字符串数组，允许空数组。\n" + ACTION_MENU,
                            {"catalog": catalog_entries(role_catalog), "world": world},
                            lambda data, candidates=role_catalog: select_proposal_ids(data, candidates, 2),
                        )
                actions = copy.deepcopy(actions)
                if mock:
                    for index, action in enumerate(actions):
                        action.proposal_id = f"r{rnd}-{role.value}-{index}"
                proposals.extend(actions)
                logger.log("proposal", rnd, role.value, {"proposals": [a.to_dict() for a in actions], "stage": "initial"})

            initial = list(proposals)
            conflicts = detect_conflicts(cfg.scenario, sim, proposals, None, rnd)
            for conflict in conflicts:
                logger.log("conflict", rnd, "system", {"conflict": conflict.to_dict()})
            if condition == "M3" and conflicts and not mock:
                involved = {action.agent for conflict in conflicts for action in conflict.actions}
                replacements = {}
                for role in Role:
                    if role.value not in involved:
                        continue
                    actions = model.ask(
                        sim, role.value,
                        f"你是{role.value}参谋。请根据冲突反馈修改本部门最多2项提案，"
                        "允许维持、撤回或换目标，必须遵守当前路网与资源。"
                        "没有真实实现的护送或替代路径时不得假定已经解决。"
                        "从本部门合法动作目录选最多2个ID，返回JSON selected_ids数组。\n" + ACTION_MENU,
                        {"world": world, "catalog": catalog_entries([a for a in catalog if a.agent == role.value]),
                         "all_proposals": [a.to_dict() for a in initial],
                         "conflicts": [c.to_dict() for c in conflicts]},
                        lambda data, role=role: select_proposal_ids(data, [a for a in catalog if a.agent == role.value], 2),
                    )
                    actions = copy.deepcopy(actions)
                    for index, action in enumerate(actions):
                        action.proposal_id = f"r{rnd}-revised-{role.name}-{index}"
                    replacements[role.value] = actions
                    logger.log("proposal", rnd, role.value, {"stage": "revised", "proposals": [a.to_dict() for a in actions]})
                proposals = [a for a in initial if a.agent not in replacements]
                proposals.extend(a for actions in replacements.values() for a in actions)
                for action in initial:
                    if action.agent in replacements:
                        logger.log("resolution", rnd, action.agent, {"replaced_proposal": action.to_dict()})
            if condition == "M1":
                selected, allocation = first_come(sim, proposals, arrival=[0] * len(proposals))
                logger.log("resolution", rnd, "M1", {"allocation": allocation})
            elif mock:
                selected = feasible_rule_selection(sim, proposals)
            else:
                def parse_selection(data):
                    actions = select_proposal_ids(data, proposals)
                    errors = validate_plan(sim, actions)
                    if errors:
                        raise ValueError(errors)
                    return actions

                selected = model.ask(
                    sim, "coordinator",
                    "你是防汛协调者。优先生命安全、关键设施、道路、资源成本。"
                    "只选择已有提案ID，返回JSON selected_ids数组，至多4个且不能重复。"
                    "程序将按ID取回原动作，禁止重写动作字段。允许空数组。"
                    "必须考虑联合资源和执行顺序。\n" + ACTION_MENU,
                    {"proposals": [a.to_dict() for a in proposals], "world": world,
                     "conflicts": [c.to_dict() for c in detect_conflicts(cfg.scenario, sim, proposals, None, rnd)]},
                    parse_selection,
                )
            logger.log("resolution", rnd, "coordinator" if condition != "M1" else "selection", {
                "decision": {"selected": [a.to_dict() for a in selected],
                             "selected_ids": [a.proposal_id for a in selected],
                             "fallback": False},
            })

        if condition in {"R", "S"}:
            conflicts = []
            for index, action in enumerate(proposals):
                if not action.proposal_id:
                    action.proposal_id = f"r{rnd}-{condition}-{index}"
            logger.log("proposal", rnd, condition, {"proposals": [a.to_dict() for a in proposals]})
        before = copy.deepcopy(sim)
        results = []
        rejected = []
        for action in sorted(selected[:4], key=lambda a: ORDER_INDEX.get(a.action, 99)):
            valid = validate_action(cfg.scenario, sim.state, action, sim.reachable)
            if not valid.ok:
                rejected.append({"action": action.to_dict(), "reason": valid.reason})
                continue
            result = sim.execute_action(action)
            results.append(result)
            logger.log("action", rnd, action.agent, {
                "action": action.to_dict(), "ok": result.ok,
                "detail": result.detail, "effect": result.effect,
            })
        successful = [result.action for result in results if result.ok]
        resolved, _ = evaluate_conflicts(conflicts, successful, before)
        totals["conflicts"] += len(conflicts)
        totals["resolved"] += resolved
        for conflict in conflicts:
            if conflict.resolved:
                consensus.append(conflict.consensus_rounds)
            logger.log("resolution", rnd, "arbiter", {
                "conflict_id": conflict.conflict_id, "resolved": conflict.resolved,
                "consensus_rounds": conflict.consensus_rounds,
                "resolution": conflict.resolution,
            })
        logger.log("round_end", rnd, "system", {
            "environment": environment, "bookkeeping": sim.end_round(),
            "proposals": [a.to_dict() for a in proposals],
            "selected": [a.to_dict() for a in selected],
            "rejected": rejected, "state_after": sim.snapshot(),
            "executed": len(results), "successful": len(successful),
        })

    # Usage is counted at the model_call events, including corrective responses.
    usage = [model.tokens_in, model.tokens_out, model.latency_ms]
    mean_consensus = round(sum(consensus) / len(consensus), 3) if consensus else 0.0
    row = metric_row(episode_id, condition, cfg.scenario.id, cfg.seed, sim,
                     totals["conflicts"], totals["resolved"], mean_consensus, *usage)
    logger.log("episode_end", payload={
        "metrics": sim.metrics(), "protocol_version": "v2",
        "model_calls": model.calls, "corrections": model.corrections,
        "decision_failures": model.failures,
        "model": cfg.model_name,
    }, tokens_in=usage[0], tokens_out=usage[1], latency_ms=usage[2], model=cfg.model_name)
    logger.close()
    return row
