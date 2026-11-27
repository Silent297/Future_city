"""Aggregation, bootstrap CI, figures and metrics recomputation.

CLI: python -m c06.analysis --runs runs/mvp --out figures/
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .scenarios import load_scenario
from .simulator import Simulator
from .types import Action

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


# --------------------------------------------------------------------------
# Loading / recomputation (T7)
# --------------------------------------------------------------------------
def load_metrics(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "metrics.csv" if run_dir.is_dir() else run_dir
    if not path.exists():
        raise FileNotFoundError(f"metrics.csv not found: {path}")
    return pd.read_csv(path, encoding="utf-8")


def _read_events(log_path: Path) -> dict[str, list[dict]]:
    episodes: dict[str, list[dict]] = defaultdict(list)
    with log_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            episodes[row["episode_id"]].append(row)
    return dict(episodes)


def recompute_episode(events: list[dict]) -> dict:
    """Replay accepted actions through a fresh simulator and rebuild the metric row."""
    first = events[0]
    episode_id = first["episode_id"]
    scenario_id = first["scenario"]
    condition = first["condition"]
    seed = int(first["seed"])
    sc = load_scenario(scenario_id)
    sim = Simulator(sc, seed=seed)
    action_rows = [e for e in events if e["event"] == "action"]
    conflict_rows = [e for e in events if e["event"] == "conflict"]
    arbiter_rows = [
        e for e in events if e["event"] == "resolution" and e.get("agent") == "arbiter"
    ]
    by_round: dict[int, list[dict]] = defaultdict(list)
    for row in action_rows:
        by_round[int(row["round"])].append(row)

    for rnd in range(1, sc.rounds + 1):
        sim.begin_round(rnd)
        for row in by_round.get(rnd, []):
            # Replay both successful and failed executions: a failed action
            # still consumes the simulator's resource-waste counter.
            sim.execute_action(Action.from_dict(row["payload"]["action"]))
        sim.end_round()

    resolved_by_id: dict[str, dict] = {}
    for row in arbiter_rows:
        p = row["payload"]
        resolved_by_id[p["conflict_id"]] = p
    conflicts = len(conflict_rows)
    resolved = sum(1 for p in resolved_by_id.values() if p.get("resolved"))
    consensus_vals = [
        p.get("consensus_rounds", 0) for p in resolved_by_id.values() if p.get("resolved")
    ]
    consensus = round(sum(consensus_vals) / len(consensus_vals), 3) if consensus_vals else 0.0
    tokens_in = sum(e.get("tokens_in", 0) for e in events if e["event"] != "episode_end")
    tokens_out = sum(e.get("tokens_out", 0) for e in events if e["event"] != "episode_end")
    latency = sum(e.get("latency_ms", 0) for e in events if e["event"] != "episode_end")
    from .runner import metric_row

    return metric_row(
        episode_id, condition, scenario_id, seed, sim, conflicts, resolved, consensus, tokens_in, tokens_out, latency
    )


def recompute_metrics(run_dir: Path) -> pd.DataFrame:
    run_dir = Path(run_dir)
    log_path = run_dir / "log.jsonl" if run_dir.is_dir() else run_dir
    episodes = _read_events(log_path)
    rows = [recompute_episode(evs) for evs in episodes.values()]
    return pd.DataFrame(rows, columns=METRIC_FIELDS).sort_values("episode_id").reset_index(drop=True)


def verify_metrics(run_dir: Path, rtol: float = 1e-6) -> tuple[bool, list[str]]:
    """Compare metrics.csv with a fresh replay of log.jsonl."""
    run_dir = Path(run_dir)
    original = load_metrics(run_dir).sort_values("episode_id").reset_index(drop=True)
    replay = recompute_metrics(run_dir)
    problems: list[str] = []
    if set(original["episode_id"]) != set(replay["episode_id"]):
        problems.append("episode sets differ")
    numeric = [c for c in METRIC_FIELDS if c not in {"episode_id", "condition", "scenario"}]
    merged = original.merge(replay, on="episode_id", suffixes=("_orig", "_replay"))
    for col in numeric:
        a, b = merged.get(f"{col}_orig"), merged.get(f"{col}_replay")
        if a is None or b is None:
            continue
        for eid, x, y in zip(merged["episode_id"], a, b):
            try:
                if abs(float(x) - float(y)) > rtol * max(1.0, abs(float(x))):
                    problems.append(f"{eid}:{col} {x} != {y}")
            except (TypeError, ValueError):
                if x != y:
                    problems.append(f"{eid}:{col} {x} != {y}")
    return (not problems), problems


# --------------------------------------------------------------------------
# Aggregation / bootstrap
# --------------------------------------------------------------------------
def bootstrap_ci(
    values: list[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Return (mean, low, high) with a percentile bootstrap."""
    if not values:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int((alpha / 2) * (n_boot - 1))]
    hi = means[int((1 - alpha / 2) * (n_boot - 1))]
    return (sum(values) / n, lo, hi)


def aggregate(df: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    groups = []
    for (cond, scen), part in df.groupby(["condition", "scenario"], sort=True):
        vals = [float(x) for x in part["loss"]]
        mean, lo, hi = bootstrap_ci(vals, n_boot=n_boot)
        groups.append(
            {
                "condition": cond,
                "scenario": scen,
                "n": len(vals),
                "loss_mean": round(mean, 4),
                "loss_std": round(part["loss"].std(ddof=0) if len(vals) > 1 else 0.0, 4),
                "loss_ci_low": round(lo, 4),
                "loss_ci_high": round(hi, 4),
                "tokens_mean": round(float(part["tokens_in"].mean() + part["tokens_out"].mean()), 2),
                "resolution_rate_mean": round(float(part["resolution_rate"].mean()), 4),
            }
        )
    return pd.DataFrame(groups)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def make_figures(df: pd.DataFrame, agg: pd.DataFrame, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    conditions = sorted(df["condition"].unique())
    scenarios = sorted(df["scenario"].unique())
    width = 0.8 / max(1, len(conditions))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, cond in enumerate(conditions):
        part = agg[agg["condition"] == cond].set_index("scenario").reindex(scenarios)
        x = [j + i * width for j in range(len(scenarios))]
        y = part["loss_mean"].fillna(0).tolist()
        err_low = (part["loss_mean"] - part["loss_ci_low"]).fillna(0).tolist()
        err_high = (part["loss_ci_high"] - part["loss_mean"]).fillna(0).tolist()
        ax.bar(x, y, width=width, label=cond, yerr=[err_low, err_high], capsize=3)
    ax.set_xticks([j + (len(conditions) - 1) * width / 2 for j in range(len(scenarios))])
    ax.set_xticklabels(scenarios)
    ax.set_ylabel("Composite loss index (0-1)")
    ax.set_xlabel("Scenario")
    ax.set_title("Loss by mechanism and scenario (bootstrap 95% CI)")
    ax.legend(title="Condition")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = out_dir / "fig_loss_by_condition_scenario.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    paths.append(p1)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for cond in conditions:
        part = df[df["condition"] == cond]
        ax.scatter(
            part["tokens_in"] + part["tokens_out"],
            part["loss"],
            label=cond,
            alpha=0.75,
            s=40,
        )
    ax.set_xlabel("Tokens per episode")
    ax.set_ylabel("Composite loss index (0-1)")
    ax.set_title("Cost vs loss")
    ax.legend(title="Condition")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p2 = out_dir / "fig_cost_vs_loss.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    paths.append(p2)

    fig, ax = plt.subplots(figsize=(7, 4))
    for cond in conditions:
        part = agg[agg["condition"] == cond]
        ax.plot(part["scenario"], part["resolution_rate_mean"], marker="o", label=cond)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Scenario")
    ax.set_ylabel("Conflict resolution rate")
    ax.set_title("Coordination process: conflict resolution rate")
    ax.legend(title="Condition")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    p3 = out_dir / "fig_resolution_rate.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    paths.append(p3)
    return paths


# --------------------------------------------------------------------------
# Case trajectory
# --------------------------------------------------------------------------
def extract_case(log_path: Path, episode_id: str, rnd: int) -> list[dict]:
    out: list[dict] = []
    with log_path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row["episode_id"] != episode_id or row.get("round") != rnd:
                continue
            if row["event"] in {"observation", "blackboard"}:
                continue
            out.append(
                {
                    "episode_id": episode_id,
                    "round": rnd,
                    "agent": row.get("agent"),
                    "event": row["event"],
                    "payload": json.dumps(row.get("payload", {}), ensure_ascii=False),
                }
            )
    return out


def write_case(log_path: Path, episode_id: str, rnd: int, path: Path) -> Path:
    rows = extract_case(log_path, episode_id, rnd)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["episode_id", "round", "agent", "event", "payload"])
        writer.writeheader()
        writer.writerows(rows)
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m c06.analysis")
    parser.add_argument("--runs", default="runs/mock", help="run directory containing log.jsonl/metrics.csv")
    parser.add_argument("--out", default="figures", help="output directory")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--case-episode", default="S3-M3-0")
    parser.add_argument("--case-round", type=int, default=3)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args(argv)

    run_dir = Path(args.runs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_verify and (run_dir / "metrics.csv").exists() and (run_dir / "log.jsonl").exists():
        ok, problems = verify_metrics(run_dir)
        print(f"[verify] metrics.csv replay {'OK' if ok else 'MISMATCH'}")
        for p in problems[:10]:
            print("  ", p)

    replay = recompute_metrics(run_dir)
    replay.to_csv(out_dir / "metrics_recomputed.csv", index=False, encoding="utf-8")
    print(f"[recompute] {len(replay)} episodes -> {out_dir / 'metrics_recomputed.csv'}")

    df = load_metrics(run_dir)
    agg = aggregate(df, n_boot=args.bootstrap)
    agg.to_csv(out_dir / "aggregate.csv", index=False, encoding="utf-8")
    print(f"[aggregate] {len(agg)} condition×scenario cells -> {out_dir / 'aggregate.csv'}")

    for p in make_figures(df, agg, out_dir):
        print(f"[figure] {p}")

    log_path = run_dir / "log.jsonl"
    if log_path.exists():
        case_path = out_dir / f"case_{args.case_episode}_r{args.case_round}.csv"
        write_case(log_path, args.case_episode, args.case_round, case_path)
        print(f"[case] {case_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())