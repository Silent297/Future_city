"""Aligned proposal/selection factorial, incident forks and pressure grid."""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from .actions import ORDER_INDEX
from .agents import ACTION_MENU, _forecast
from .decision import select_proposal_ids, validate_plan, world_description
from .llm import OpenAICompatibleClient
from .mechanism import OfflineClient, catalog_entries, fixed_selection, labeled_catalog, rule_proposals
from .revised import ModelDecision
from .robustness import generate_variant, projected_loss, search_selection
from .runner import EpisodeLogger, append_metrics, metric_row
from .scenarios import parse_scenario
from .simulator import Simulator
from .types import Action, Role

CONTROLLERS = {"RF": ("rule", "fixed"), "RS": ("rule", "search"),
               "MF": ("model", "fixed"), "MS": ("model", "search"), "FULL": ("full", "search")}
INCIDENTS = ["none", "road", "pump", "demand"]
RESOURCE_LEVELS = [.5, 1.0, 1.5]
RAIN_LEVELS = [.75, 1.0, 1.25]


def decision_world(sim, seed):
    return world_description(sim) | {"forecast_next2": _forecast(sim.scenario, sim.state.round, seed),
                                   "pump_deployments": [asdict(x) for x in sim.state.pump_deployments]}


def pressure_variant(base, seed, resource_index=1, rain_index=1):
    data = generate_variant(base, seed)
    for name in ["pumps", "rescue_teams", "ambulances", "traffic_units", "repair_crews", "shelters", "supplies"]:
        data["resources"][name] = max(1, round(data["resources"][name] * RESOURCE_LEVELS[resource_index]))
    for event in data["events"]:
        event["rain"] = round(event["rain"] * RAIN_LEVELS[rain_index], 3)
    parse_scenario(data)
    return data


def inject_incident(sim, kind):
    if kind == "none":
        return {"kind": kind, "realized_units": 0}
    if kind == "road":
        was_passable = sim.road_passable()["R4"]
        was_closed = sim.state.road_closed.get("R4", False)
        sim.state.road_closed["R4"] = True
        return {"kind": kind, "edge": "R4", "previously_passable": was_passable,
                "previously_closed": was_closed, "realized_units": int(was_passable)}
    if kind == "pump":
        free = sim.state.resources.pumps
        deployed = len(sim.state.pump_deployments)
        sim.state.resources.pumps = 0
        sim.state.pump_deployments.clear()
        return {"kind": kind, "lost_free_pumps": free, "lost_active_deployments": deployed,
                "realized_units": free + deployed}
    if kind == "demand":
        sim.state.trapped["D"] += 90
        sim.trapped_generated += 90
        return {"kind": kind, "target": "D", "additional_trapped": 90, "realized_units": 90}
    raise ValueError(kind)


def candidate_search(sim, proposals, seed):
    """Same bounded selector for rule- and model-generated candidate sets."""
    forecast = _forecast(sim.scenario, sim.state.round, seed)
    cache = {}
    def score(actions):
        key = tuple(a.proposal_id for a in actions)
        if key not in cache:
            cache[key] = projected_loss(sim, actions, forecast)
        return cache[key]
    beam = [[]]
    for _ in range(4):
        pool = {tuple(a.proposal_id for a in p): p for p in beam}
        for plan in beam:
            for action in proposals:
                if action in plan or validate_plan(sim, plan + [action]):
                    continue
                new = sorted(plan + [action], key=lambda a: (ORDER_INDEX.get(a.action, 99), a.proposal_id))
                pool[tuple(a.proposal_id for a in new)] = new
        beam = sorted(pool.values(), key=lambda p: (score(p), len(p), tuple(a.proposal_id for a in p)))[:3]
    best = beam[0]
    diagnostics = {"search_evaluations": len(cache), "candidate_count": len(proposals),
                   "projected_loss": score(best), "width": 3, "depth": 4, "horizon": 2,
                   "top_predictions": [{"ids": [a.proposal_id for a in p], "projected_loss": score(p)} for p in beam]}
    return best, diagnostics


def read_parent(folder):
    raw = (folder / "log.jsonl").read_bytes()
    events = [json.loads(l) for l in raw.decode("utf-8").splitlines()]
    start = next(e["payload"] for e in events if e["event"] == "episode_start")
    end = next(e for e in events if e["event"] in {"episode_end", "prefix_end"})
    return events, start, end, hashlib.sha256(raw).hexdigest()


def run_episode(job, scenario_data, out, client, mock=False, parent_folder=None):
    sim = Simulator(parse_scenario(scenario_data), job["seed"])
    controller = job["condition"]
    proposer, finalizer = CONTROLLERS[controller]
    logger = EpisodeLogger(out / "log.jsonl", job["id"], controller, job["scenario"], job["seed"], False)
    model = ModelDecision(client, logger, "empty")
    parent_events = []
    parent_hash = None
    prefix_tokens = 0
    if parent_folder is not None:
        parent_events, parent_start, _, parent_hash = read_parent(parent_folder)
        assert parent_start["job"]["condition"] == controller and parent_start["job"]["seed"] == job["seed"]
        assert parent_start["scenario_data"] == scenario_data
        prefix_tokens = sum(e["tokens_in"] + e["tokens_out"] for e in parent_events
                            if e["round"] in [1, 2] and e["payload"].get("kind") == "model_call")
    started = time.perf_counter()
    logger.log("episode_start", payload={"protocol_version": "closedloop-v1", "job": job,
               "scenario_data": scenario_data, "mock": mock, "decision_failure_policy": "empty",
               "parent_episode": job.get("prefix_id"), "parent_log_sha256": parent_hash,
               "parent_directory": str(parent_folder) if parent_folder else None,
               "reused_prefix_tokens": prefix_tokens, "reused_prefix_rounds": 2 if parent_events else 0})
    try:
        for rnd in range(1, 3 if job["experiment"] == "prefix" else 6):
            sim.begin_round(rnd)
            incident = inject_incident(sim, job.get("incident", "none")) if job["experiment"] == "shock" and rnd == 3 else None
            if incident is not None:
                logger.log("incident", rnd, "system", incident)
            world = decision_world(sim, job["seed"])
            catalog = labeled_catalog(sim)
            logger.log("observation", rnd, "audit", {"world": world, "catalog": catalog_entries(catalog)})
            if parent_events and rnd <= 2:
                source = next(e["payload"] for e in parent_events if e["round"] == rnd and e["event"] == "resolution" and e["agent"] == "finalizer")
                selected = [Action.from_dict(a) for a in source["selected"]]
                proposals = [Action.from_dict(a) for a in source["proposals"]]
                logger.log("prefix_reuse", rnd, "system", {"source_episode": job["prefix_id"], "source_log_sha256": parent_hash,
                           "charged_model_calls": 0, "note": "Replay actual parent decisions, no new model response."})
                diagnostics = {"prefix_reused": True}
            else:
                proposals = []
                if proposer == "full":
                    proposals = catalog
                elif proposer == "rule":
                    proposals = rule_proposals(sim, catalog)
                    for role in Role:
                        logger.log("proposal", rnd, role.value, {"proposals": [a.to_dict() for a in proposals if a.agent == role.value]})
                else:
                    for role in Role:
                        candidates = [a for a in catalog if a.agent == role.value]
                        visible_incident = incident if incident and incident["kind"] != "none" else None
                        payload = {"world": world, "catalog": catalog_entries(candidates), "incident": visible_incident}
                        actions = model.ask(sim, role.value,
                            f"你是{role.value}部门参谋。与其他部门共享当前态势，优先生命安全与设施恢复。"
                            "从本部门catalog选至多2个id，返回JSON selected_ids数组，允许空数组。"
                            "目录为空则返回空数组。关注资源、剩余轮次和已发生事件。\n" + ACTION_MENU,
                            payload, lambda data, candidates=candidates: select_proposal_ids(data, candidates, 2))
                        proposals.extend(actions)
                        logger.log("proposal", rnd, role.value, {"proposals": [a.to_dict() for a in actions]})
                if controller == "FULL":
                    selected, diagnostics = search_selection(sim, catalog, job["seed"])
                elif finalizer == "search":
                    selected, diagnostics = candidate_search(sim, proposals, job["seed"])
                else:
                    selected, skipped = fixed_selection(sim, proposals)
                    diagnostics = {"fixed_skipped": skipped}
            logger.log("resolution", rnd, "finalizer", {"proposals": [a.to_dict() for a in proposals],
                       "selected": [a.to_dict() for a in selected], "selected_ids": [a.proposal_id for a in selected],
                       "fallback": False, "diagnostics": diagnostics})
            assert not validate_plan(sim, selected)
            for action in sorted(selected, key=lambda a: ORDER_INDEX.get(a.action, 99)):
                result = sim.execute_action(action)
                assert result.ok, result.detail
                logger.log("action", rnd, action.agent, {"action": action.to_dict(), "ok": result.ok,
                           "detail": result.detail, "effect": result.effect})
            bookkeeping = sim.end_round()
            if parent_events and rnd <= 2:
                expected = next(e["payload"]["state_after"] for e in parent_events if e["round"] == rnd and e["event"] == "round_end")
                assert sim.snapshot() == expected, "Shared prefix reconstruction differs"
            logger.log("round_end", rnd, "system", {"state_after": sim.snapshot(), "bookkeeping": bookkeeping,
                       "metrics": sim.metrics(), "executed": len(selected)})
        row = metric_row(job["id"], controller, job["scenario"], job["seed"], sim, 0, 0, 0,
                         model.tokens_in, model.tokens_out, model.latency_ms)
        logger.log("prefix_end" if job["experiment"] == "prefix" else "episode_end", payload={"metrics": sim.metrics(), "calls": model.calls, "corrections": model.corrections,
                   "failures": model.failures, "wall_seconds": time.perf_counter() - started,
                   "reused_prefix_tokens": prefix_tokens, "charged_tokens": model.tokens_in + model.tokens_out,
                   "trajectory_tokens_including_reused_prefix": model.tokens_in + model.tokens_out + prefix_tokens},
                   tokens_in=model.tokens_in, tokens_out=model.tokens_out, latency_ms=model.latency_ms,
                   model=client.model if client else "rule")
        return row
    finally:
        logger.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--job-file", required=True, type=Path)
    p.add_argument("--scenario-file", required=True, type=Path)
    p.add_argument("--parent-dir", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mock", action="store_true")
    a = p.parse_args()
    if (a.out / "log.jsonl").exists() or (a.out / "metrics.csv").exists():
        raise SystemExit("Existing episode will not be overwritten")
    job = json.loads(a.job_file.read_text(encoding="utf-8"))
    data = json.loads(a.scenario_file.read_text(encoding="utf-8"))
    client = OfflineClient() if a.mock else (OpenAICompatibleClient.from_env() if job["condition"] in ["MF", "MS"] else None)
    row = run_episode(job, data, a.out, client, a.mock, a.parent_dir)
    if job["experiment"] == "prefix":
        append_metrics(a.out / "prefix_metrics.csv", [row], fresh=True)
        (a.out / "prefix_complete.json").write_text(json.dumps({"id": job["id"],
            "log_sha256": hashlib.sha256((a.out / "log.jsonl").read_bytes()).hexdigest()}), encoding="utf-8")
    else:
        append_metrics(a.out / "metrics.csv", [row], fresh=True)
    print(f"completed {job['id']}", flush=True)


if __name__ == "__main__":
    main()
