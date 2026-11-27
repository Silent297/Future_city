"""Episode runner and CLI (spec §8).

Single episode:
    python -m c06.run --scenario S1 --condition R --seed 0 --out runs/smoke
Mock grid:
    python -m c06.run --all --mock-llm --conditions R,S,M1,M2,M3 --seeds 0 --out runs/mock
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import copy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .actions import (
    MAX_ACTIONS_PER_ROUND,
    resource_requirements,
    validate_action,
)
from .agents import (
    LLMRolePolicy,
    LLMSingleAgentPolicy,
    MockRolePolicy,
    MockSingleAgentPolicy,
    PolicyOutput,
    build_blackboard,
    build_observation,
    llm_coordinator,
    make_policy,
    mock_role_proposals,
    parse_proposals,
)
from .llm import LLMError, OpenAICompatibleClient, client_or_none
from .protocol import (
    coordinator_select,
    detect_conflicts,
    first_come,
    negotiate,
    rule_policy,
)
from .scenarios import load_scenario
from .simulator import Simulator
from .types import (
    ALL_CONDITIONS,
    Action,
    ActionType,
    Condition,
    Conflict,
    Role,
    Scenario,
)

SCENARIO_CHOICES = ["S1", "S2", "S3", "all"]
CONDITION_CHOICES = ["R", "S", "M1", "M2", "M3", "M4", "all"]
MVP_CONDITIONS = ["R", "S", "M1", "M2", "M3"]
FULL_CONDITIONS = ["R", "S", "M1", "M2", "M3", "M4"]
LOCAL_INFO = {"M1", "M4"}
SHARED_INFO = {"M2", "M3"}
COORDINATED = {"M2", "M3", "M4"}

METRIC_FIELDS = [
    "episode_id",
    "condition",
    "scenario",
    "seed",
    "loss",
    "untreated_trapped",
    "critical_outage_rounds",
    "water_depth_time",
    "road_closure_rounds",
    "resource_waste",
    "worst_district_loss",
    "gini",
    "conflicts",
    "resolved_conflicts",
    "resolution_rate",
    "consensus_rounds",
    "tokens_in",
    "tokens_out",
    "cost_estimate",
    "latency_ms",
]

TZ = timezone(timedelta(hours=8))


def now_iso() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def price_rates() -> tuple[float, float]:
    """Optional CNY per 1M tokens; defaults 0 so mock runs cost nothing."""
    return (
        float(os.environ.get("C06_PRICE_IN", "0") or 0),
        float(os.environ.get("C06_PRICE_OUT", "0") or 0),
    )


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
class EpisodeLogger:
    def __init__(self, path: Path, episode_id: str, condition: str, scenario: str, seed: int, append: bool):
        self.path = path
        self.episode_id = episode_id
        self.condition = condition
        self.scenario = scenario
        self.seed = seed
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a" if append else "w", encoding="utf-8")
        self.rows: list[dict] = []

    def log(
        self,
        event: str,
        rnd: int | None = None,
        agent: str | None = None,
        payload: dict | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: int = 0,
        model: str = "mock",
        prompt_hash: str = "",
    ) -> dict:
        row = {
            "ts": now_iso(),
            "episode_id": self.episode_id,
            "condition": self.condition,
            "scenario": self.scenario,
            "seed": self.seed,
            "round": rnd,
            "agent": agent,
            "event": event,
            "payload": payload or {},
            "tokens_in": int(tokens_in),
            "tokens_out": int(tokens_out),
            "latency_ms": int(latency_ms),
            "model": model,
            "prompt_hash": prompt_hash,
        }
        self.fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        self.fh.flush()
        return row

    def close(self) -> None:
        self.fh.close()


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def normalize_authority(action: Action) -> Action:
    """S has no division of labour: map actions to the executing department."""
    if action.action in {ActionType.ROAD_CONTROL.value, ActionType.REROUTE.value}:
        action.agent = Role.TRAFFIC.value
    elif action.action == ActionType.POWER_CONTROL.value:
        action.agent = Role.ENERGY.value
    elif action.action == ActionType.ISSUE_ALERT.value:
        action.agent = Role.METEOROLOGY.value
    else:
        action.agent = Role.EMERGENCY.value
    return action


def evaluate_conflicts(
    conflicts: list[Conflict], selected: list[Action], sim: Simulator
) -> tuple[int, float]:
    """Mark each conflict resolved iff the final selection is internally consistent."""
    selected_keys = {a.key() for a in selected}
    resolved = 0
    consensus: list[int] = []
    for c in conflicts:
        acts = c.actions
        participating = [a for a in acts if a.key() in selected_keys]
        if not participating:
            c.resolved = False
            c.resolution = "no affected action executed"
            continue
        if c.type.value == "resource":
            ok = True
            for res in {r for a in acts for r in resource_requirements(a)}:
                need = sum(
                    resource_requirements(a).get(res, 0)
                    for a in acts
                    if a.key() in selected_keys
                )
                have = int(getattr(sim.state.resources, res))
                if need > have:
                    ok = False
                    break
        elif c.type.value == "contradictory":
            ok = sum(1 for a in acts if a.key() in selected_keys) <= 1
        elif c.type.value == "reachability":
            ok = any(
                a.action in {ActionType.EVACUATE.value, ActionType.DISPATCH_RESCUE.value, ActionType.POWER_CONTROL.value}
                for a in participating
            ) and not (
                any(a.action == ActionType.ROAD_CONTROL.value and a.mode == "close" for a in acts if a.key() in selected_keys)
                and any(
                    a.action in {ActionType.EVACUATE.value, ActionType.DISPATCH_RESCUE.value, ActionType.POWER_CONTROL.value}
                    for a in acts
                    if a.key() in selected_keys
                )
            )
        else:
            ok = False
        c.resolved = ok
        if ok:
            c.resolution = c.resolution or "final selection consistent"
            if c.consensus_rounds <= 0:
                c.consensus_rounds = 1
            resolved += 1
            consensus.append(c.consensus_rounds)
        else:
            c.resolution = c.resolution or "left unresolved in final selection"
    rate = resolved / len(conflicts) if conflicts else 0.0
    mean_consensus = sum(consensus) / len(consensus) if consensus else 0.0
    return resolved, round(mean_consensus, 3)


def metric_row(
    episode_id: str,
    condition: str,
    scenario: str,
    seed: int,
    sim: Simulator,
    conflicts: int,
    resolved: int,
    consensus: float,
    tokens_in: int,
    tokens_out: int,
    latency_ms: int,
) -> dict:
    m = sim.metrics()
    raw = m["raw"]
    pin, pout = price_rates()
    cost = tokens_in / 1_000_000 * pin + tokens_out / 1_000_000 * pout
    return {
        "episode_id": episode_id,
        "condition": condition,
        "scenario": scenario,
        "seed": seed,
        "loss": m["loss"],
        "untreated_trapped": raw["final_trapped"],
        "critical_outage_rounds": raw["critical_outage_rounds"],
        "water_depth_time": m["water_depth_time"],
        "road_closure_rounds": raw["road_closure_rounds"],
        "resource_waste": raw["resource_waste"],
        "worst_district_loss": m["worst_district_loss"],
        "gini": m["gini"],
        "conflicts": conflicts,
        "resolved_conflicts": resolved,
        "resolution_rate": round(resolved / conflicts, 4) if conflicts else 0.0,
        "consensus_rounds": consensus,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_estimate": round(cost, 6),
        "latency_ms": latency_ms,
    }


# --------------------------------------------------------------------------
# Episode
# --------------------------------------------------------------------------
@dataclass
class EpisodeConfig:
    scenario: Scenario
    condition: str
    seed: int
    out_dir: Path
    policy: object
    single_policy: object
    coordinator: object | None
    append_log: bool = False
    model_name: str = "mock"
    protocol_version: str = "v1"
    decision_failure: str = "abort"


def run_episode(cfg: EpisodeConfig) -> dict:
    if cfg.protocol_version == "v2":
        from .revised import run_episode as run_revised_episode
        return run_revised_episode(cfg)
    sc = cfg.scenario
    cond = cfg.condition
    sim = Simulator(sc, seed=cfg.seed)
    episode_id = f"{sc.id}-{cond}-{cfg.seed}"
    log_path = cfg.out_dir / "log.jsonl"
    logger = EpisodeLogger(log_path, episode_id, cond, sc.id, cfg.seed, cfg.append_log)
    tokens_in = tokens_out = latency = 0
    all_conflicts: list[Conflict] = []

    logger.log(
        "episode_start",
        agent="system",
        payload={
            "scenario_name": sc.name,
            "rounds": sc.rounds,
            "n_nodes": len(sc.nodes),
            "n_edges": len(sc.edges),
            "critical_total": sum(1 for n in sc.nodes if n.critical),
            "initial_resources": sc.resources.to_dict(),
            "designed_conflicts": [
                {"round": c.round, "type": c.type, "agents": c.agents, "description": c.description}
                for c in sc.designed_conflicts
            ],
            "mock": cfg.model_name == "mock",
            "prompt_template": "c06-v1",
        },
    )

    for rnd in range(1, sc.rounds + 1):
        env_info = sim.begin_round(rnd)
        round_conflicts: list[Conflict] = []
        observations: dict[str, dict] = {}
        blackboard = build_blackboard(sc, sim) if cond in SHARED_INFO else None

        # 1. observations
        if cond in {"M1", "M2", "M3", "M4"}:
            for role in Role:
                obs = build_observation(sc, sim, role.value, cfg.seed)
                observations[role.value] = obs.private
                logger.log("observation", rnd, role.value, {"observation": obs.private, "summary": obs.summary})
            if blackboard is not None:
                logger.log("blackboard", rnd, "shared", {"blackboard": blackboard})
        else:
            logger.log("observation", rnd, cond, {"full_state": sim.snapshot()})

        # 2. proposals
        proposals: list[Action] = []
        if cond == "R":
            actions = rule_policy(sim)
            for a in actions:
                proposals.append(a)
                logger.log("proposal", rnd, a.agent, {"proposal": a.to_dict(), "source": "rule"})
        elif cond == "S":
            out: PolicyOutput = cfg.single_policy.propose(sc, sim, cond)
            tokens_in += out.tokens_in
            tokens_out += out.tokens_out
            latency += out.latency_ms
            for a in out.actions[:MAX_ACTIONS_PER_ROUND]:
                proposals.append(normalize_authority(a))
            logger.log(
                "proposal",
                rnd,
                "S",
                {
                    "proposals": [a.to_dict() for a in proposals],
                    "source": "single_llm",
                    "parse_note": out.meta.get("parse_error", ""),
                    "raw": out.meta.get("raw", ""),
                },
                out.tokens_in,
                out.tokens_out,
                out.latency_ms,
                out.model,
                out.prompt_hash,
            )
        else:
            for role in Role:
                obs = build_observation(sc, sim, role.value, cfg.seed)
                out = cfg.policy.propose(role.value, sc, sim, obs, blackboard, cond)
                tokens_in += out.tokens_in
                tokens_out += out.tokens_out
                latency += out.latency_ms
                for a in out.actions[:2]:
                    a.agent = role.value
                    proposals.append(a)
                logger.log(
                    "proposal",
                    rnd,
                    role.value,
                    {
                        "proposals": [a.to_dict() for a in out.actions[:2]],
                        "source": "llm" if out.model != "mock" else "mock",
                        "parse_note": out.meta.get("parse_error", ""),
                    },
                    out.tokens_in,
                    out.tokens_out,
                    out.latency_ms,
                    out.model,
                    out.prompt_hash,
                )

        # 3. conflict detection (agent conditions only)
        selected: list[Action] = []
        if cond in {"M1", "M2", "M3", "M4"}:
            obs_for_conflicts = observations if cond in {"M1", "M3", "M4"} else None
            round_conflicts = detect_conflicts(sc, sim, proposals, obs_for_conflicts, rnd)
            all_conflicts.extend(round_conflicts)
            for c in round_conflicts:
                logger.log("conflict", rnd, "system", {"conflict": c.to_dict()})

            if cond == "M3":
                original_proposals = list(proposals)
                proposals, messages, round_conflicts = negotiate(sim, proposals, round_conflicts)
                for action in original_proposals:
                    if action not in proposals:
                        logger.log("resolution", rnd, action.agent, {"withdrawn_action": action.to_dict()})
                for m in messages:
                    logger.log("message", rnd, m["agent"], {"message": m})
                for c in round_conflicts:
                    logger.log(
                        "resolution",
                        rnd,
                        "negotiation",
                        {
                            "conflict_id": c.conflict_id,
                            "resolved": c.resolved,
                            "resolution": c.resolution,
                            "consensus_rounds": c.consensus_rounds,
                        },
                    )

            if cond == "M1":
                # All departments submit simultaneously; ties break by role
                # priority 应急 > 交通 > 能源 > 气象 (spec §6.2).
                selected, allocation = first_come(sim, proposals, arrival=[0] * len(proposals))
                logger.log("resolution", rnd, "M1", {"mode": "first_come", "allocation": allocation})
            else:
                usage: dict = {}
                chooser = cfg.coordinator
                selected, payload = coordinator_select(
                    sim, proposals, round_conflicts, context="blackboard" if blackboard else "local_summary", chooser=chooser
                )
                if chooser is not None and getattr(chooser, "last", None):
                    usage = dict(chooser.last)
                    tokens_in += int(usage.get("tokens_in", 0))
                    tokens_out += int(usage.get("tokens_out", 0))
                    latency += int(usage.get("latency_ms", 0))
                logger.log(
                    "resolution",
                    rnd,
                    "coordinator",
                    {"mode": "coordinator", "decision": payload, "usage": usage},
                    usage.get("tokens_in", 0),
                    usage.get("tokens_out", 0),
                    usage.get("latency_ms", 0),
                    usage.get("model", cfg.model_name),
                    usage.get("prompt_hash", ""),
                )

        else:
            selected = proposals

        # 4. hard validation then execution
        accepted: list[Action] = []
        for a in selected[:MAX_ACTIONS_PER_ROUND]:
            vr = validate_action(sc, sim.state, a, sim.reachable)
            if not vr.ok:
                logger.log("resolution", rnd, a.agent, {"rejected_action": a.to_dict(), "reason": vr.reason})
                continue
            accepted.append(a)
        before_execution = copy.deepcopy(sim)
        results = sim.execute_actions(accepted)
        for r in results:
            logger.log(
                "action",
                rnd,
                r.action.agent,
                {"action": r.action.to_dict(), "ok": r.ok, "detail": r.detail, "effect": r.effect},
            )
        successful = [result.action for result in results if result.ok]
        evaluate_conflicts(round_conflicts, successful, before_execution)
        for conflict in round_conflicts:
            logger.log("resolution", rnd, "arbiter", {
                "conflict_id": conflict.conflict_id,
                "resolved": conflict.resolved,
                "resolution": conflict.resolution,
                "consensus_rounds": conflict.consensus_rounds,
                "evaluation_stage": "after_execution",
            })

        book = sim.end_round()
        logger.log(
            "round_end",
            rnd,
            "system",
            {
                "environment": env_info,
                "bookkeeping": book,
                "proposals": [a.to_dict() for a in proposals],
                "selected": [a.to_dict() for a in accepted],
                "rejected": [
                    a.to_dict() for a in selected if a.key() not in {x.key() for x in accepted}
                ],
                "state_after": sim.snapshot(),
                "conflicts": [c.conflict_id for c in round_conflicts],
            },
        )

    # 5. episode metrics
    m = sim.metrics()
    resolved_total = sum(1 for c in all_conflicts if c.resolved)
    consensus_vals = [c.consensus_rounds for c in all_conflicts if c.resolved]
    consensus = round(sum(consensus_vals) / len(consensus_vals), 3) if consensus_vals else 0.0
    row = metric_row(
        episode_id, cond, sc.id, cfg.seed, sim, len(all_conflicts), resolved_total, consensus, tokens_in, tokens_out, latency
    )
    logger.log(
        "episode_end",
        agent="system",
        payload={
            "metrics": m,
            "conflict_count": len(all_conflicts),
            "resolved_conflicts": resolved_total,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "latency_ms": latency,
            "model": cfg.model_name,
        },
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=latency,
        model=cfg.model_name,
    )
    logger.close()
    row["_sim"] = sim
    return row


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_csv(value: str | None, allowed: list[str], default: list[str]) -> list[str]:
    if not value:
        return default
    parts = [p.strip() for p in value.split(",") if p.strip()]
    bad = [p for p in parts if p not in allowed]
    if bad:
        raise SystemExit(f"unknown values {bad}; allowed {allowed}")
    return parts


def build_episode_grid(args) -> list[tuple[str, str, int]]:
    scenarios = ["S1", "S2", "S3"] if args.all or args.scenario == "all" else [args.scenario]
    if args.conditions:
        conditions = parse_csv(args.conditions, ALL_CONDITIONS, MVP_CONDITIONS)
    elif args.condition == "all":
        conditions = MVP_CONDITIONS
    else:
        conditions = [args.condition]
    if args.seeds:
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    else:
        seeds = [args.seed]
    return [(sc, cond, seed) for sc in scenarios for cond in conditions for seed in seeds]


def read_completed(log_path: Path) -> set[str]:
    done: set[str] = set()
    if not log_path.exists():
        return done
    with log_path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == "episode_end":
                done.add(row.get("episode_id", ""))
    return done


def append_metrics(path: Path, rows: list[dict], fresh: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = fresh or not path.exists()
    with path.open("a" if not write_header else "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=METRIC_FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in METRIC_FIELDS})


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m c06.run", description="C06 urban flood mechanism experiment")
    p.add_argument("--scenario", choices=SCENARIO_CHOICES, default="S1")
    p.add_argument("--condition", choices=CONDITION_CHOICES, default="R")
    p.add_argument("--conditions", help="comma list, e.g. R,S,M1,M2,M3")
    p.add_argument("--all", action="store_true", help="all three scenarios")
    p.add_argument("--seed", type=int, default=int(os.environ.get("C06_SEED", "0") or 0))
    p.add_argument("--seeds", help="comma list, e.g. 0,1,2")
    p.add_argument("--out", default="runs/smoke")
    p.add_argument("--mock-llm", action="store_true", help="use the deterministic mock policy")
    p.add_argument("--resume", action="store_true", help="skip episodes already in log.jsonl")
    p.add_argument("--protocol-version", choices=["v1", "v2"], default="v1")
    p.add_argument("--decision-failure", choices=["abort", "empty"], default="abort")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    grid = build_episode_grid(args)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = Path.cwd() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    metrics_path = out_dir / "metrics.csv"

    need_llm = any(cond != "R" for _, cond, _ in grid)
    client = None
    if not args.mock_llm:
        if need_llm:
            client = client_or_none()
            if client is None:
                raise SystemExit(
                    "LLM conditions need C06_API_BASE/C06_API_KEY/C06_MODEL or --mock-llm"
                )
        policy = make_policy(False, client)
        single = LLMSingleAgentPolicy(client) if client else None
        coordinator = llm_coordinator(client) if client else None
        model_name = client.model if client else "rule"
    else:
        policy = MockRolePolicy()
        single = MockSingleAgentPolicy()
        coordinator = None
        model_name = "mock"

    completed = read_completed(log_path) if args.resume else set()
    fresh = not args.resume
    if fresh:
        for p in (log_path, metrics_path):
            if p.exists():
                p.unlink()
        append_metrics(metrics_path, [], fresh=True)

    rows: list[dict] = []
    for scenario_id, cond, seed in grid:
        episode_id = f"{scenario_id}-{cond}-{seed}"
        if episode_id in completed:
            print(f"[skip] {episode_id}")
            continue
        sc = load_scenario(scenario_id)
        cfg = EpisodeConfig(
            scenario=sc,
            condition=cond,
            seed=seed,
            out_dir=out_dir,
            policy=policy,
            single_policy=single,
            coordinator=coordinator,
            append_log=not fresh,
            model_name=model_name if cond != "R" else "rule",
            protocol_version=args.protocol_version,
            decision_failure=args.decision_failure,
        )
        row = run_episode(cfg)
        rows.append(row)
        append_metrics(metrics_path, [row], fresh=False)
        print(
            f"[done] {episode_id} loss={row['loss']:.4f} conflicts={row['conflicts']} "
            f"resolved={row['resolved_conflicts']} tokens={row['tokens_in']}+{row['tokens_out']}"
        )
        fresh = False  # subsequent episodes must append

    print(f"episodes={len(rows)} out={out_dir}")
    print(f"log={log_path}")
    print(f"metrics={metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
