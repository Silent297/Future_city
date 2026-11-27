"""Held-out rules, shared-field ablations and staged single-planner controls."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

from .actions import ORDER_INDEX
from .agents import ACTION_MENU, _forecast
from .decision import select_proposal_ids, validate_plan, world_description
from .llm import OpenAICompatibleClient
from .mechanism import OfflineClient, catalog_entries, fixed_selection, labeled_catalog, role_view, rule_proposals
from .protocol import rule_policy
from .revised import ModelDecision
from .runner import EpisodeLogger, append_metrics, metric_row
from .scenarios import load_scenario, parse_scenario
from .simulator import Simulator
from .types import Action, Event, Role

CONDITIONS = ["RBASE", "RSAFE", "RSEARCH", "MULTI", "NO_REPAIR", "NO_ROAD", "NO_TRAPPED", "NO_BACKUP", "SINGLE1", "SINGLE5"]
MASKS = {"NO_REPAIR": "repair", "NO_ROAD": "road", "NO_TRAPPED": "trapped", "NO_BACKUP": "backup"}


def masked_view(sim, role, seed, mask=None):
    view = role_view(sim, role, seed, True)
    shared = view["shared"]
    if mask == "repair":
        shared.pop("repair_rounds_left")
    elif mask == "road":
        shared["state"].pop("road_passable")
        shared["state"].pop("road_closed")
    elif mask == "trapped":
        shared["state"].pop("trapped")
        shared["state"]["accumulators"].pop("untreated_trapped_total")
    elif mask == "backup":
        shared.pop("generator_rounds_left")
        shared.pop("battery_rounds_left")
    elif mask is not None:
        raise ValueError(mask)
    return view


def safe_rule_candidates(sim):
    """Protect restoration and avoid controls with no benefit in this toy loss."""
    candidates = []
    seen = set()
    for action in rule_policy(sim, candidate_limit=None):
        if action.action == "dispatch_rescue" and action.mode is None:
            action.mode = "team"
        if action.action == "power_control" and action.mode == "cut":
            # Electrical exposure is not a separate benefit in this simulator.
            continue
        if action.action == "request_support" and sim.scenario.rounds - sim.state.round < 2:
            continue
        if action.key() not in seen:
            seen.add(action.key())
            candidates.append(action)
    # Explicitly offer restoration of pumps and grid-connected hospital supply.
    for target in [*sim.state.hospital_power, *sim.state.pump_powered]:
        action = Action("能源", "power_control", target, "restore", 1)
        if action.key() not in seen and not validate_plan(sim, [action]):
            # Exclude already-restored no-ops.
            trial = copy.deepcopy(sim)
            trial.execute_action(action)
            if trial.snapshot() != sim.snapshot():
                candidates.append(action)
    return candidates


def safe_priority(sim, action):
    if action.action == "power_control":
        return 500 if action.target in sim.state.substation_status else 450
    if action.action in {"dispatch_rescue", "evacuate"}:
        capacity = 5 if action.mode == "ambulance" else 30
        return 300 + min(sim.state.trapped.get(action.target, 0), capacity * action.amount)
    if action.action == "open_shelter":
        return 280 if sim._free_shelter_capacity() < 100 else 20
    return {"deploy_pump": 200, "issue_alert": 150, "request_support": 100, "road_control": 50, "reroute": 40}.get(action.action, 0)


def safe_selection(sim, candidates=None):
    candidates = safe_rule_candidates(sim) if candidates is None else candidates
    chosen = []
    for action in sorted(candidates, key=lambda a: (-safe_priority(sim, a), a.key())):
        if len(chosen) < 4 and not validate_plan(sim, chosen + [action]):
            chosen.append(action)
    return chosen


def projected_loss(sim, actions, forecast):
    """Two-step rollout uses public rain forecasts, never future scripted shocks."""
    trial = copy.deepcopy(sim)
    for action in sorted(actions, key=lambda a: ORDER_INDEX.get(a.action, 99)):
        if not trial.execute_action(action).ok:
            return float("inf")
    trial.end_round()
    trial.scenario.events = [Event(round=x["round"], rain=x["rain_mm_h"], notes="forecast-only projection") for x in forecast]
    for rnd in range(sim.state.round + 1, min(sim.scenario.rounds, sim.state.round + 2) + 1):
        trial.begin_round(rnd)
        for action in sorted(safe_selection(trial), key=lambda a: ORDER_INDEX.get(a.action, 99)):
            trial.execute_action(action)
        trial.end_round()
    return trial.metrics()["loss"]


def search_selection(sim, catalog, seed):
    # Fixed search width/depth and candidate pool, not tuned on test outcomes.
    candidates = [a for a in catalog if not (a.action == "power_control" and a.mode == "cut")]
    candidates = sorted(candidates, key=lambda a: (-safe_priority(sim, a), a.key()))[:24]
    by_key = {a.key(): a for a in catalog}
    for action in safe_rule_candidates(sim):
        if action.key() in by_key and by_key[action.key()] not in candidates:
            candidates.append(by_key[action.key()])
    forecast = _forecast(sim.scenario, sim.state.round, seed)
    cache = {}
    def score(actions):
        key = tuple(a.proposal_id for a in actions)
        if key not in cache:
            cache[key] = projected_loss(sim, actions, forecast)
        return cache[key]
    beam = [[]]
    for _ in range(4):
        pool = {tuple(a.proposal_id for a in plan): plan for plan in beam}
        for plan in beam:
            for action in candidates:
                if action in plan or validate_plan(sim, plan + [action]):
                    continue
                new = sorted(plan + [action], key=lambda a: (ORDER_INDEX.get(a.action, 99), a.proposal_id))
                pool[tuple(a.proposal_id for a in new)] = new
        beam = sorted(pool.values(), key=lambda p: (score(p), len(p), tuple(a.proposal_id for a in p)))[:3]
    return beam[0], {"search_evaluations": len(cache), "candidate_count": len(candidates),
                     "projected_loss": score(beam[0]), "horizon": 2, "beam_width": 3}


def generate_variant(base, seed):
    import random
    rng = random.Random(f"heldout-20261127:{base['id']}:{seed}")
    data = copy.deepcopy(base)
    for event in data["events"]:
        event["rain"] = round(event["rain"] * rng.uniform(.8, 1.2), 2)
        event["trapped_new"] = {k: max(0, round(v * rng.uniform(.75, 1.25))) for k, v in event.get("trapped_new", {}).items()}
        event["notes"] = "held-out synthetic parameter variant; original event types retained"
    for node in data["nodes"]:
        if node["type"] == "district":
            node["pop"] = max(1, round(node["pop"] * rng.uniform(.9, 1.1)))
    for name in ["pumps", "rescue_teams", "traffic_units", "repair_crews"]:
        data["resources"][name] = max(1, data["resources"][name] + rng.choice([-1, 0, 1]))
    data["name"] += f" 参数变体{seed}"
    parse_scenario(data)
    return data


def run_episode(scenario_data, condition, seed, out, client, mock=False):
    scenario = parse_scenario(scenario_data)
    sim = Simulator(scenario, seed)
    logger = EpisodeLogger(out / "log.jsonl", f"{scenario.id}-{condition}-{seed}", condition, scenario.id, seed, False)
    decision = ModelDecision(client, logger, "empty")
    started = time.perf_counter()
    logger.log("episode_start", payload={"protocol_version": "robustness-v1", "scenario_data": scenario_data,
               "mock": mock, "decision_failure_policy": "empty", "mask": MASKS.get(condition),
               "model": client.model if client else "rule", "base_calls_per_round": 0 if condition.startswith("R") else (1 if condition == "SINGLE1" else 5)})
    try:
        for rnd in range(1, 6):
            sim.begin_round(rnd)
            world = world_description(sim) | {"forecast_next2": _forecast(scenario, rnd, seed)}
            catalog = labeled_catalog(sim)
            logger.log("observation", rnd, "audit", {"world": world, "catalog": catalog_entries(catalog), "audit_only": True})
            proposals = []
            if condition == "RBASE":
                proposals = rule_proposals(sim, catalog)
                selected, skipped = fixed_selection(sim, proposals)
                logger.log("rule_decision", rnd, "rule", {"fixed_skipped": skipped})
            elif condition == "RSAFE":
                lookup = {a.key(): a for a in catalog}
                proposals = [lookup[a.key()] for a in safe_rule_candidates(sim) if a.key() in lookup]
                selected = safe_selection(sim, proposals)
            elif condition == "RSEARCH":
                proposals = catalog
                selected, diagnostics = search_selection(sim, catalog, seed)
                logger.log("rule_decision", rnd, "search", diagnostics)
            elif condition == "SINGLE1":
                proposals = catalog
                selected = ask_joint(decision, sim, "planner", {"world": world, "catalog": catalog_entries(catalog)}, catalog)
            else:
                for role in Role:
                    candidates = [a for a in catalog if a.agent == role.value]
                    view = masked_view(sim, role.value, seed, MASKS.get(condition))
                    payload = {"catalog": catalog_entries(candidates), "view": view}
                    if condition == "SINGLE5":
                        agent = "planner_" + role.name
                        payload["earlier_drafts"] = [a.to_dict() for a in proposals]
                        system = "你是同一位防汛规划者，现在分步扫描一个部门的动作，整合先前草案。"
                    else:
                        agent = role.value
                        system = f"你是{role.value}部门参谋。"
                    system += "优先生命与设施恢复。仅使用给定观测。从本次catalog选最多2个id，返回JSON selected_ids数组；目录为空必须返回空数组。\n" + ACTION_MENU
                    actions = decision.ask(sim, agent, system, payload,
                        lambda data, candidates=candidates: select_proposal_ids(data, candidates, 2))
                    logger.log("proposal", rnd, role.value, {"proposals": [a.to_dict() for a in actions], "view": view})
                    proposals.extend(actions)
                selected = ask_joint(decision, sim, "planner_final" if condition == "SINGLE5" else "coordinator",
                                     {"world": world, "proposals": [a.to_dict() for a in proposals]}, proposals)
            logger.log("resolution", rnd, "finalizer", {"proposals": [a.to_dict() for a in proposals],
                       "selected": [a.to_dict() for a in selected], "selected_ids": [a.proposal_id for a in selected], "fallback": False})
            assert not validate_plan(sim, selected)
            for action in sorted(selected, key=lambda a: ORDER_INDEX.get(a.action, 99)):
                result = sim.execute_action(action)
                logger.log("action", rnd, action.agent, {"action": action.to_dict(), "ok": result.ok, "detail": result.detail, "effect": result.effect})
                if not result.ok:
                    raise RuntimeError("prevalidated action failed")
            sim.end_round()
            logger.log("round_end", rnd, "system", {"state_after": sim.snapshot(), "executed": len(selected)})
        row = metric_row(f"{scenario.id}-{condition}-{seed}", condition, scenario.id, seed, sim, 0, 0, 0,
                         decision.tokens_in, decision.tokens_out, decision.latency_ms)
        logger.log("episode_end", payload={"metrics": sim.metrics(), "calls": decision.calls, "corrections": decision.corrections,
                   "decision_failures": decision.failures, "wall_seconds": time.perf_counter() - started},
                   tokens_in=decision.tokens_in, tokens_out=decision.tokens_out, latency_ms=decision.latency_ms,
                   model=client.model if client else "rule")
        return row
    finally:
        logger.close()


def ask_joint(decision, sim, agent, payload, candidates):
    def parse(data):
        actions = select_proposal_ids(data, candidates)
        errors = validate_plan(sim, actions)
        if errors:
            raise ValueError(errors)
        return actions
    return decision.ask(sim, agent, "你是防汛规划决策者，优先生命、关键设施、道路与资源。"
                        "从给定catalog或proposals选择至多4个已有ID；考虑联合资源和执行顺序。"
                        "返回JSON selected_ids数组，允许空数组。\n" + ACTION_MENU, payload, parse)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario-file", required=True, type=Path)
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mock", action="store_true")
    a = p.parse_args()
    if (a.out / "log.jsonl").exists() or (a.out / "metrics.csv").exists():
        raise SystemExit("Existing episode will not be overwritten")
    client = OfflineClient() if a.mock else (None if a.condition.startswith("R") else OpenAICompatibleClient.from_env())
    row = run_episode(json.loads(a.scenario_file.read_text(encoding="utf-8")), a.condition, a.seed, a.out, client, a.mock)
    append_metrics(a.out / "metrics.csv", [row], fresh=True)
    print(f"completed {row['episode_id']}", flush=True)


if __name__ == "__main__":
    main()
