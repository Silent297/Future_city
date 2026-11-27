"""Check the key numbers in the C06 paper against the frozen tables in this repo.

Usage (from the repository root):
    python tools/check_paper_numbers.py

The script only reads files included in the release: per-episode metrics,
analysis tables, supplementary tables and the source hashes recorded in each
manifest.  Raw model/process logs are intentionally not required.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOL = 2e-4

checks: list[tuple[str, bool, str]] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    checks.append((name, bool(condition), detail))


def approx(actual: float, expected: float, tol: float = TOL) -> bool:
    return abs(float(actual) - float(expected)) <= tol


def one(df: pd.DataFrame, **where):
    mask = pd.Series(True, index=df.index)
    for key, value in where.items():
        mask &= df[key] == value
    subset = df[mask]
    if len(subset) != 1:
        raise AssertionError(f"expected one row for {where}, got {len(subset)}")
    return subset.iloc[0]


def load(rel: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / rel)


def main() -> int:
    # --- 1. Workload counts -------------------------------------------------
    batch_sizes = {
        "formal_deepseek_fresh_n5": 60,
        "mechanisms_deepseek_n5": 90,
        "robustness_deepseek_n5": 150,
        "closedloop_deepseek_n5": 315,
        "recovery_deepseek_n5": 80,
    }
    sizes = {
        batch: len(load(f"runs/{batch}/metrics.csv"))
        for batch in batch_sizes
    }
    for batch, expected in batch_sizes.items():
        check(f"{batch}: {expected} episodes", sizes[batch] == expected, f"actual={sizes[batch]}")
    check("formal trajectories total = 695", sum(sizes.values()) == 695, f"actual={sum(sizes.values())}")

    search_pairs = load("runs/search_diagnostic_v2/state_pairs.csv")
    check("search diagnostics = 300 states", len(search_pairs) == 300, f"actual={len(search_pairs)}")
    repair_plan = json.loads((ROOT / "runs/road_candidate_repair_v1/plan.json").read_text(encoding="utf-8"))
    check("candidate repair simulations = 20", len(repair_plan["jobs"]) == 20, f"actual={len(repair_plan['jobs'])}")

    # --- 2. Main experiment (60) -------------------------------------------
    main_pairs = load("runs/formal_deepseek_fresh_n5/analysis/paired_effects.csv")
    m2_s = one(main_pairs, scenario="fixed_scenarios_pooled", first="S", second="M2")
    check("main M2-S mean = -0.1131", approx(m2_s["mean_delta"], -0.113125), f"actual={m2_s['mean_delta']:.6f}")
    check("main M2-S improves 14/15", int(m2_s["negative_count"]) == 14 and int(m2_s["n"]) == 15)
    m3_m2 = one(main_pairs, scenario="fixed_scenarios_pooled", first="M2", second="M3")
    check("main M3-M2 mean = +0.0221", approx(m3_m2["mean_delta"], 0.022124), f"actual={m3_m2['mean_delta']:.6f}")
    check("main M3-M2 improves only 3/15", int(m3_m2["negative_count"]) == 3)

    # --- 3. Mechanism experiment (90) --------------------------------------
    mech = load("runs/mechanisms_deepseek_n5/analysis/factorial_effects.csv")
    share = one(mech, experiment="E1", effect="share_main", scenario="fixed_scenarios_pooled")
    check("mechanism shared-state effect = -0.0520", approx(share["mean_delta"], -0.051951), f"actual={share['mean_delta']:.6f}")
    check("mechanism shared-state improves 14/15", int(share["negative_count"]) == 14)
    propose = one(mech, experiment="E2", effect="model_proposer_main", scenario="fixed_scenarios_pooled")
    check("mechanism model-proposal effect = -0.0611", approx(propose["mean_delta"], -0.061055), f"actual={propose['mean_delta']:.6f}")
    check("mechanism model-proposal improves 15/15", int(propose["negative_count"]) == 15)
    finalize = one(mech, experiment="E1", effect="model_finalizer_main", scenario="fixed_scenarios_pooled")
    check("mechanism model-finalizer mean = -0.0223", approx(finalize["mean_delta"], -0.022298), f"actual={finalize['mean_delta']:.6f}")
    check(
        "mechanism model-finalizer CI crosses zero",
        float(finalize["ci_low"]) < 0 < float(finalize["ci_high"]),
        f"CI=[{finalize['ci_low']:.6f}, {finalize['ci_high']:.6f}]",
    )

    # --- 4. Strong rules / budget (150) ------------------------------------
    robust_pairs = load("runs/robustness_deepseek_n5/analysis/paired_effects.csv")
    search_minus_multi = one(robust_pairs, experiment="strong_rules", first="RSEARCH", second="MULTI", scenario="fixed_families_pooled")
    check("MULTI-RSEARCH = +0.0704", approx(search_minus_multi["mean_delta"], 0.070437), f"actual={search_minus_multi['mean_delta']:.6f}")
    budget = one(robust_pairs, experiment="budget", first="MULTI", second="SINGLE5", scenario="fixed_families_pooled")
    check("SINGLE5-MULTI = -0.0031", approx(budget["mean_delta"], -0.003053), f"actual={budget['mean_delta']:.6f}")
    check(
        "budget difference CI crosses zero",
        float(budget["ci_low"]) < 0 < float(budget["ci_high"]),
        f"CI=[{budget['ci_low']:.6f}, {budget['ci_high']:.6f}]",
    )
    robust_agg = load("runs/robustness_deepseek_n5/analysis/aggregate.csv")
    multi_loss = float(robust_agg.loc[robust_agg.condition == "MULTI", "loss_mean"].mean())
    search_loss = float(robust_agg.loc[robust_agg.condition == "RSEARCH", "loss_mean"].mean())
    check("MULTI mean loss = 0.4515", approx(multi_loss, 0.451459, 5e-4), f"actual={multi_loss:.6f}")
    check("RSEARCH mean loss = 0.3810", approx(search_loss, 0.381023, 5e-4), f"actual={search_loss:.6f}")

    # --- 5. Closed loop (315) ----------------------------------------------
    closed = load("runs/closedloop_deepseek_n5/analysis/core_effects.csv")
    model_proposal = one(closed, experiment="core", effect="model_proposals_fixed", family="fixed_families_pooled")
    check("closed-loop model proposal = -0.0930", approx(model_proposal["mean_delta"], -0.092965), f"actual={model_proposal['mean_delta']:.6f}")
    check("closed-loop model proposal improves 15/15", int(model_proposal["negative_count"]) == 15)
    search_finalize = one(closed, experiment="core", effect="search_rule_proposals", family="fixed_families_pooled")
    check("closed-loop search finalize = -0.0833", approx(search_finalize["mean_delta"], -0.083349), f"actual={search_finalize['mean_delta']:.6f}")
    check("closed-loop search finalize improves 15/15", int(search_finalize["negative_count"]) == 15)
    interaction = one(closed, experiment="core", effect="interaction", family="fixed_families_pooled")
    check("closed-loop interaction = +0.0927", approx(interaction["mean_delta"], 0.092694), f"actual={interaction['mean_delta']:.6f}")

    # --- 6. Recovery (80) and candidate repair (20) ------------------------
    shocks = load("runs/recovery_deepseek_n5/analysis/shock_effects.csv")
    road_mf = one(shocks, condition="MF", incident="road")
    road_rf = one(shocks, condition="RF", incident="road")
    road_rs = one(shocks, condition="RS", incident="road")
    road_ms = one(shocks, condition="MS", incident="road")
    check("road incident: MF recovers 5/5", int(road_mf["recovered"]) == 5)
    check("road incident: RF recovers 0/5", int(road_rf["recovered"]) == 0)
    check("road incident: RS recovers 0/5", int(road_rs["recovered"]) == 0)
    check("road incident: MS recovers 4/5", int(road_ms["recovered"]) == 4)

    recovery_agg = load("runs/recovery_deepseek_n5/analysis/aggregate.csv")
    none_rf = one(recovery_agg, condition="RF", incident="none")
    none_rs = one(recovery_agg, condition="RS", incident="none")
    none_mf = one(recovery_agg, condition="MF", incident="none")
    check("no-incident: rules stay near 0.004-0.005", float(none_rf["loss_mean"]) < 0.006 and float(none_rs["loss_mean"]) < 0.006, f"RF={none_rf['loss_mean']:.6f}, RS={none_rs['loss_mean']:.6f}")
    check("no-incident: model is worse", float(none_mf["loss_mean"]) > 0.03, f"MF={none_mf['loss_mean']:.6f}")

    repair = load("runs/road_candidate_repair_v1/effects.csv")
    repair_road = one(repair, condition="RF", incident="road")
    check("road repair: 0.411710 -> 0.007906", approx(repair_road["original_loss"], 0.411710) and approx(repair_road["repaired_loss"], 0.007906), f"{repair_road['original_loss']:.6f} -> {repair_road['repaired_loss']:.6f}")

    # --- 7. Source provenance ----------------------------------------------
    hash_checked = 0
    for batch in batch_sizes:
        manifest = json.loads((ROOT / f"runs/{batch}/manifest.json").read_text(encoding="utf-8"))
        snapshot = ROOT / f"runs/{batch}/source_snapshot"
        for rel, expected in manifest.get("source_sha256", {}).items():
            normalized = rel.replace("\\", "/")
            # The per-batch snapshot is the exact code used for that batch; the
            # top-level src/ is the final unified version and may differ.
            path = snapshot / normalized
            if not path.exists():
                path = ROOT / normalized
            if not path.exists():
                check(f"{batch}: source present {rel}", False, "missing from release")
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            check(f"{batch}: source hash {rel}", actual == expected, f"{actual[:12]} vs {expected[:12]}")
            hash_checked += 1

    # --- report -------------------------------------------------------------
    failures = [item for item in checks if not item[1]]
    for name, ok, detail in checks:
        mark = "PASS" if ok else "FAIL"
        suffix = f" ({detail})" if detail else ""
        print(f"[{mark}] {name}{suffix}")
    print(f"\n{len(checks) - len(failures)}/{len(checks)} checks passed; {hash_checked} source files hashed.")
    if failures:
        print("FAILED:")
        for name, _, detail in failures:
            print(f"  - {name}: {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())