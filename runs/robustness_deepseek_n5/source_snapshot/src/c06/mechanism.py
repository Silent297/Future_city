"""Orthogonal participation mechanisms, isolated from the archived v2 loop."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from .actions import ORDER_INDEX
from .agents import ACTION_MENU, _forecast, build_observation
from .decision import action_catalog, select_proposal_ids, validate_plan, world_description
from .llm import LLMResponse, OpenAICompatibleClient
from .protocol import action_priority, detect_conflicts, rule_policy
from .revised import ModelDecision, catalog_entries
from .runner import EpisodeLogger, append_metrics, evaluate_conflicts, metric_row
from .scenarios import load_scenario
from .simulator import Simulator
from .types import ROLE_PRIORITY, Role

# Tuple = share cross-department state with proposers, proposer, finalizer.
CONDITIONS = {
    "I0F": (False, "model", "fixed"), "I0M": (False, "model", "model"),
    "I1F": (True, "model", "fixed"), "I1M": (True, "model", "model"),
    "RR": (True, "rule", "fixed"), "RM": (True, "rule", "model"),
}
EXPERIMENTS = {"E1": ["I0F", "I0M", "I1F", "I1M"], "E2": ["RR", "RM", "I1F", "I1M"]}


def role_view(sim, role, seed, shared):
    world = world_description(sim)
    common_names = ("nodes", "edges", "depots", "rounds_total", "rounds_remaining", "rules", "loss_weights")
    # The public resource ledger and feasibility service are deliberately common
    # to all arms; this is not a test of completely isolated departments.
    common = {k: world[k] for k in common_names}
    common.update(round=sim.state.round, resources=sim.state.resources.to_dict())
    return {"common": common,
            "private": build_observation(sim.scenario, sim, role, seed).private,
            "shared": (world | {"forecast_next2": _forecast(sim.scenario, sim.state.round, seed)}) if shared else None,
            "information_contract": "公共路网/规则/资源账本与本部门单项可行性查询始终可用；shared决定是否提供其他部门完整态势。"}


def labeled_catalog(sim):
    actions = action_catalog(sim)
    counts = {r.value: 0 for r in Role}
    for action in actions:
        # Do not expose other departments' catalog lengths through global IDs.
        action.proposal_id = f"r{sim.state.round}-{Role(action.agent).name}-{counts[action.agent]}"
        counts[action.agent] += 1
    return actions


def fixed_order(action):
    # State-independent priorities. Feasibility checks are the same public tool.
    ranks = {r.value: i for i, r in enumerate(ROLE_PRIORITY)}
    return (-action_priority(action), ranks[action.agent], action.proposal_id)


def fixed_selection(sim, proposals):
    chosen = []
    skipped = []
    for action in sorted(proposals, key=fixed_order):
        reason = ["four_action_budget"] if len(chosen) == 4 else validate_plan(sim, chosen + [action])
        if reason:
            skipped.append({"proposal_id": action.proposal_id, "reason": reason})
        else:
            chosen.append(action)
    return chosen, skipped


def rule_proposals(sim, catalog):
    lookup = {a.key(): a for a in catalog}
    out = []
    counts = {r.value: 0 for r in Role}
    seen = set()
    for candidate in rule_policy(sim, candidate_limit=None):
        if candidate.action == "dispatch_rescue" and candidate.mode is None:
            candidate.mode = "team"
        canonical = lookup.get(candidate.key())
        if canonical is None or canonical.key() in seen or counts[canonical.agent] >= 2:
            continue
        seen.add(canonical.key())
        counts[canonical.agent] += 1
        out.append(canonical)
    return out


class OfflineClient:
    """Deterministic contract exercise, never scientific model evidence."""
    model = "mock"

    def chat(self, messages):
        import json
        payload = json.loads(messages[1]["content"])
        entries = payload.get("catalog", payload.get("proposals", []))
        # A single action guarantees joint feasibility for contract smoke tests.
        ids = [entries[0].get("id", entries[0].get("proposal_id"))] if entries else []
        return LLMResponse(json.dumps({"selected_ids": ids}), model="mock")


def run_episode(scenario, condition, seed, out, client, mock=False):
    shared, proposer, finalizer = CONDITIONS[condition]
    sim = Simulator(scenario, seed)
    episode = f"{scenario.id}-{condition}-{seed}"
    logger = EpisodeLogger(out / "log.jsonl", episode, condition, scenario.id, seed, False)
    model = ModelDecision(client, logger, "empty")
    logger.log("episode_start", payload={"protocol_version": "mechanism-v1", "mock": mock,
               "shared": shared, "proposer": proposer, "finalizer": finalizer,
               "decision_failure_policy": "empty", "model": client.model if client else "rule"})
    conflicts_total = resolved_total = 0
    try:
        for rnd in range(1, scenario.rounds + 1):
            environment = sim.begin_round(rnd)
            world = world_description(sim) | {"forecast_next2": _forecast(scenario, rnd, seed)}
            logger.log("observation", rnd, "audit", {"world": world, "audit_only": True})
            catalog = labeled_catalog(sim)
            logger.log("catalog", rnd, "audit", {"entries": catalog_entries(catalog), "audit_only": True})
            proposals = []
            rule_actions = rule_proposals(sim, catalog) if proposer == "rule" else []
            for role in Role:
                view = role_view(sim, role.value, seed, shared)
                candidates = [a for a in catalog if a.agent == role.value]
                logger.log("observation", rnd, role.value, {"view": view})
                if proposer == "rule":
                    selected = [a for a in rule_actions if a.agent == role.value]
                elif candidates:
                    selected = model.ask(sim, role.value,
                        f"你是{role.value}参谋。以联合生命安全和设施恢复为目标，提出最多2项本部门动作。"
                        "仅使用提供的观测，未知信息不可假定已知。公共资源账本和单项可行性工具可用。"
                        "只选catalog的id字段，返回JSON selected_ids字符串数组，允许空数组。\n" + ACTION_MENU,
                        {"catalog": catalog_entries(candidates), "view": view},
                        lambda data, candidates=candidates: select_proposal_ids(data, candidates, 2))
                else:
                    selected = []
                proposals.extend(selected)
                logger.log("proposal", rnd, role.value, {"proposals": [a.to_dict() for a in selected]})
            conflicts = detect_conflicts(scenario, sim, proposals, None, rnd)
            for conflict in conflicts:
                logger.log("conflict", rnd, "system", {"conflict": conflict.to_dict()})
            if finalizer == "fixed":
                selected, skipped = fixed_selection(sim, proposals)
            else:
                def parse(data):
                    actions = select_proposal_ids(data, proposals)
                    errors = validate_plan(sim, actions)
                    if errors:
                        raise ValueError(errors)
                    return actions
                selected = model.ask(sim, "coordinator",
                    "你是防汛协调者。优先生命安全、关键设施、道路、资源成本。"
                    "只选择已有提案ID，返回JSON selected_ids数组，至多4个且不能重复。"
                    "按ID取回原动作，禁止重写动作字段。允许空数组。考虑联合资源和执行顺序。\n" + ACTION_MENU,
                    {"proposals": [a.to_dict() for a in proposals], "world": world,
                     "conflicts": [c.to_dict() for c in conflicts]}, parse)
                skipped = []
            logger.log("resolution", rnd, "finalizer", {"decision": {"selected": [a.to_dict() for a in selected],
                       "selected_ids": [a.proposal_id for a in selected], "fallback": False}, "fixed_skipped": skipped})
            assert not validate_plan(sim, selected)
            before = copy.deepcopy(sim)
            successful = []
            for action in sorted(selected, key=lambda a: ORDER_INDEX.get(a.action, 99)):
                result = sim.execute_action(action)
                logger.log("action", rnd, action.agent, {"action": action.to_dict(), "ok": result.ok,
                           "detail": result.detail, "effect": result.effect})
                if not result.ok:
                    raise RuntimeError("prevalidated action execution failed")
                successful.append(action)
            resolved, _ = evaluate_conflicts(conflicts, successful, before)
            conflicts_total += len(conflicts)
            resolved_total += resolved
            for conflict in conflicts:
                logger.log("resolution", rnd, "arbiter", {"conflict_id": conflict.conflict_id,
                           "resolved": conflict.resolved, "consensus_rounds": 0, "resolution": conflict.resolution})
            logger.log("round_end", rnd, "system", {"environment": environment, "bookkeeping": sim.end_round(),
                       "proposals": [a.to_dict() for a in proposals], "selected": [a.to_dict() for a in selected],
                       "rejected": [], "state_after": sim.snapshot(), "executed": len(successful), "successful": len(successful)})
        row = metric_row(episode, condition, scenario.id, seed, sim, conflicts_total, resolved_total, 0,
                         model.tokens_in, model.tokens_out, model.latency_ms)
        logger.log("episode_end", payload={"metrics": sim.metrics(), "model_calls": model.calls,
                   "corrections": model.corrections, "decision_failures": model.failures,
                   "protocol_version": "mechanism-v1"}, tokens_in=model.tokens_in, tokens_out=model.tokens_out,
                   latency_ms=model.latency_ms, model=client.model if client else "rule")
        return row
    finally:
        logger.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True, choices=["S1", "S2", "S3"])
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    if (args.out / "log.jsonl").exists() or (args.out / "metrics.csv").exists():
        raise SystemExit("Existing episode output will not be overwritten")
    client = OfflineClient() if args.mock else (None if args.condition == "RR" else OpenAICompatibleClient.from_env())
    row = run_episode(load_scenario(args.scenario), args.condition, args.seed, args.out, client, args.mock)
    append_metrics(args.out / "metrics.csv", [row], fresh=True)
    print(f"completed {row['episode_id']}", flush=True)


if __name__ == "__main__":
    main()
