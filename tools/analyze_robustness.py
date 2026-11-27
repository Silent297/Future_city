"""Audit variant-specific replay, masks and budgets; estimate fixed contrasts."""
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import shutil
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c06.actions import ORDER_INDEX
from c06.agents import _forecast
from c06.analysis import bootstrap_ci
from c06.decision import validate_plan, world_description
from c06.mechanism import catalog_entries, fixed_selection, labeled_catalog, rule_proposals
from c06.robustness import MASKS, masked_view, safe_rule_candidates, safe_selection, search_selection
from c06.runner import metric_row
from c06.scenarios import parse_scenario
from c06.simulator import Simulator
from c06.types import Action, Role
from analyze_mechanisms import stratified_ci

PAIRS = {"strong_rules": [("RBASE", "RSAFE"), ("RBASE", "RSEARCH"), ("RSAFE", "MULTI"), ("RSEARCH", "MULTI")],
         "information": [("MULTI", x) for x in MASKS],
         "budget": [("MULTI", "SINGLE5"), ("MULTI", "SINGLE1"), ("SINGLE1", "SINGLE5")]}


def audit(run, plan, events, df):
    for name, digest in plan["source_sha256"].items():
        assert hashlib.sha256((run / "source_snapshot" / name).read_bytes()).hexdigest() == digest, name
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    for name, digest in plan["assets_sha256"].items():
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == digest, name
    jobs = {f"{j['scenario']}-{j['condition']}-{j['seed']}": j for j in plan["jobs"]}
    assert len(df) == len(jobs) and set(df.episode_id) == set(jobs)
    assert Counter(e["episode_id"] for e in events if e["event"] == "episode_end") == Counter(jobs.keys())
    groups = defaultdict(list)
    for event in events:
        groups[event["episode_id"]].append(event)
    details = []
    failures = []
    selections = mask_checks = base_calls_verified = 0
    for eid, es in groups.items():
        job = jobs[eid]
        c, seed = job["condition"], job["seed"]
        first = next(e["payload"] for e in es if e["event"] == "episode_start")
        data = json.loads((run / job["scenario_file"]).read_text(encoding="utf-8"))
        assert first["scenario_data"] == data and first["mock"] == plan["mock"]
        assert first["decision_failure_policy"] == "empty" and first["mask"] == MASKS.get(c)
        sim = Simulator(parse_scenario(data), seed)
        calls = [e for e in es if e["payload"].get("kind") == "model_call"]
        corrections = sum(e["payload"]["attempt"] == 1 for e in calls)
        for rnd in range(1, 6):
            sim.begin_round(rnd)
            subset = [e for e in es if e["round"] == rnd]
            world = world_description(sim) | {"forecast_next2": _forecast(sim.scenario, rnd, seed)}
            catalog = labeled_catalog(sim)
            canonical = {a.proposal_id: a.to_dict() for a in catalog}
            observed = next(e["payload"] for e in subset if e["event"] == "observation")
            assert observed["world"] == world and observed["catalog"] == catalog_entries(catalog)
            role_props = [e for e in subset if e["event"] == "proposal"]
            if not c.startswith("R") and c != "SINGLE1":
                assert [e["agent"] for e in role_props] == [r.value for r in Role]
                for e in role_props:
                    assert e["payload"]["view"] == masked_view(sim, e["agent"], seed, MASKS.get(c))
                    assert len(e["payload"]["proposals"]) <= 2
                    mask_checks += 1
            initial_calls = [e for e in subset if e["payload"].get("kind") == "model_call" and e["payload"]["attempt"] == 0]
            expected_calls = 0 if c.startswith("R") else (1 if c == "SINGLE1" else 5)
            assert len(initial_calls) == expected_calls
            base_calls_verified += expected_calls
            props_by_role = {e["agent"]: e["payload"]["proposals"] for e in role_props}
            props = [a for e in role_props for a in e["payload"]["proposals"]]
            for e in subset:
                p = e["payload"]
                if p.get("kind") != "model_call":
                    continue
                if not plan["mock"]:
                    assert e["model"] == plan["model"]
                payload = json.loads(p["messages"][1]["content"])
                if e["agent"] in {"planner", "planner_final", "coordinator"}:
                    assert payload["world"] == world
                    if e["agent"] == "planner":
                        assert payload["catalog"] == catalog_entries(catalog)
                    else:
                        assert payload["proposals"] == props
                else:
                    role = next(r for r in Role if e["agent"] in {r.value, "planner_" + r.name})
                    assert payload["view"] == masked_view(sim, role.value, seed, MASKS.get(c))
                    assert payload["catalog"] == catalog_entries([a for a in catalog if a.agent == role.value])
                    assert "world" not in payload
                    if c == "SINGLE5":
                        prior = [a for r in Role for a in props_by_role[r.value] if list(Role).index(r) < list(Role).index(role)]
                        assert payload["earlier_drafts"] == prior
            decision = next(e["payload"] for e in subset if e["event"] == "resolution" and e["agent"] == "finalizer")
            chosen = decision["selected"]
            assert not decision["fallback"] and len(chosen) <= 4
            assert decision["selected_ids"] == [a["proposal_id"] for a in chosen]
            assert len(set(decision["selected_ids"])) == len(chosen)
            assert all(a == canonical[a["proposal_id"]] for a in decision["proposals"])
            lookup = {a["proposal_id"]: a for a in decision["proposals"]}
            assert all(a == lookup[a["proposal_id"]] for a in chosen)
            if c == "RBASE":
                expected_props = rule_proposals(sim, catalog)
                expected, _ = fixed_selection(sim, expected_props)
                assert decision["proposals"] == [a.to_dict() for a in expected_props]
                assert chosen == [a.to_dict() for a in expected]
            elif c == "RSAFE":
                lookup = {a.key(): a for a in catalog}
                expected_props = [lookup[a.key()] for a in safe_rule_candidates(sim) if a.key() in lookup]
                assert decision["proposals"] == [a.to_dict() for a in expected_props]
                assert chosen == [a.to_dict() for a in safe_selection(sim, expected_props)]
            elif c == "RSEARCH":
                expected, diagnostics = search_selection(sim, catalog, seed)
                assert chosen == [a.to_dict() for a in expected]
                assert diagnostics == next(e["payload"] for e in subset if e["event"] == "rule_decision")
            elif c != "SINGLE1":
                assert props == decision["proposals"]
            assert not validate_plan(sim, [Action.from_dict(a) for a in chosen])
            actions = [e["payload"] for e in subset if e["event"] == "action"]
            assert [p["action"] for p in actions] == sorted(chosen, key=lambda a: ORDER_INDEX.get(a["action"], 99))
            for p in actions:
                result = sim.execute_action(Action.from_dict(p["action"]))
                assert result.ok and p["ok"] and p["effect"] == result.effect
                selections += 1
            sim.end_round()
            end = next(e["payload"] for e in subset if e["event"] == "round_end")
            assert end["state_after"] == sim.snapshot() and end["executed"] == len(chosen)
        end = next(e["payload"] for e in es if e["event"] == "episode_end")
        fail = [e for e in es if e["payload"].get("kind") == "decision_failure"]
        assert end["calls"] == len(calls) and end["corrections"] == corrections and end["decision_failures"] == len(fail)
        usage = [sum(e[k] for e in calls) for k in ["tokens_in", "tokens_out", "latency_ms"]]
        replay = metric_row(eid, c, job["scenario"], seed, sim, 0, 0, 0, *usage)
        row = df[df.episode_id == eid].iloc[0]
        for k, value in replay.items():
            if k in ["episode_id", "scenario", "condition"]:
                assert row[k] == value
            else:
                assert abs(float(row[k]) - float(value)) < 1e-6, (eid, k)
        for e in fail:
            failures.append(dict(episode_id=eid, condition=c, seed=seed, scenario=job["scenario"], round=e["round"], agent=e["agent"], **e["payload"]))
        details.append(dict(episode_id=eid, calls=len(calls), base_calls=len(calls) - corrections, corrections=corrections,
                            failures=len(fail), wall_seconds=end["wall_seconds"], moved=sim.metrics()["raw"]["evacuated"],
                            equal_weight_loss=sum(sim.metrics()["loss_components"].values()) / 5,
                            **{f"component_{k}": v for k, v in sim.metrics()["loss_components"].items()}))
    checks = dict(episodes=len(df), replay_ok=True, masks_and_role_views_checked=mask_checks,
                  canonical_actions_verified=selections, base_model_calls_verified=base_calls_verified,
                  semantic_failures=len(failures), mock=plan["mock"], source_and_variants_verified=True)
    return checks, pd.DataFrame(details), failures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    a = p.parse_args()
    run = a.runs.resolve()
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert all(manifest[k] == v for k, v in plan.items())
    df = pd.read_csv(run / "metrics.csv")
    es = [json.loads(l) for l in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    checks, detail, failures = audit(run, plan, es, df)
    detail = df.merge(detail, on="episode_id", validate="one_to_one")
    detail["total_tokens"] = detail.tokens_in + detail.tokens_out
    agg = detail.groupby(["scenario", "condition"]).agg(n=("loss", "size"), loss_mean=("loss", "mean"),
        loss_sample_std=("loss", "std"), equal_weight_mean=("equal_weight_loss", "mean"), tokens_mean=("total_tokens", "mean"),
        calls=("calls", "sum"), base_calls=("base_calls", "sum"), failures=("failures", "sum"),
        wall_seconds_mean=("wall_seconds", "mean"), moved_mean=("moved", "mean"), trapped_mean=("untreated_trapped", "mean"),
        outage_mean=("critical_outage_rounds", "mean"))
    effects = []
    for experiment, pairs in PAIRS.items():
        for first, second in pairs:
            groups = []
            for scenario in ["S1", "S2", "S3"]:
                pivot = df[df.scenario == scenario].pivot(index="seed", columns="condition", values="loss").sort_index()
                delta = (pivot[second] - pivot[first]).tolist()
                groups.append(delta)
                mean, low, high = bootstrap_ci(delta, n_boot=5000)
                effects.append(dict(experiment=experiment, first=first, second=second, scenario=scenario, n=len(delta),
                    mean_delta=mean, ci_low=low, ci_high=high, negative_count=sum(v < 0 for v in delta), deltas=json.dumps(delta)))
            mean, low, high = stratified_ci(groups)
            values = [v for g in groups for v in g]
            effects.append(dict(experiment=experiment, first=first, second=second, scenario="fixed_families_pooled", n=len(values),
                mean_delta=mean, ci_low=low, ci_high=high, negative_count=sum(v < 0 for v in values), deltas=json.dumps(values)))
    ratios = []
    for scenario in ["S1", "S2", "S3", "fixed_families_pooled"]:
        part = detail if scenario == "fixed_families_pooled" else detail[detail.scenario == scenario]
        token_means = part.groupby("condition").total_tokens.mean()
        ratio = float(token_means["SINGLE5"] / token_means["MULTI"]) if token_means["MULTI"] else None
        ratios.append(dict(scenario=scenario, single5_over_multi_tokens=ratio,
                           approximate_token_match=(.9 <= ratio <= 1.1) if ratio is not None else False,
                           note="mock has no actual token-matching evidence" if plan["mock"] else "predefined tolerance 0.90..1.10"))
    checks.update(model_calls=int(detail.calls.sum()), tokens_in=int(df.tokens_in.sum()), tokens_out=int(df.tokens_out.sum()),
                  total_tokens=int(detail.total_tokens.sum()), budget_matching=ratios)
    selected = {(ROOT / name).resolve() for name in manifest["sources"]}
    abandoned = []
    for folder in (run / "parts").glob("*/attempt_*"):
        if folder.resolve() not in selected:
            calls = [json.loads(l) for l in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()] if (folder / "log.jsonl").exists() else []
            abandoned.append(dict(attempt=folder.relative_to(run).as_posix(), received_tokens=sum(e["tokens_in"] + e["tokens_out"] for e in calls if e["payload"].get("kind") == "model_call")))
    checks["abandoned_attempts"] = abandoned
    checks["all_observed_tokens"] = checks["total_tokens"] + sum(x["received_tokens"] for x in abandoned)
    out = run / "analysis"
    if out.exists():
        backup = run / "_work/backup" / f"analysis.{datetime.now():%Y%m%d-%H%M%S%f}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out, backup)
    out.mkdir(exist_ok=True)
    detail.to_csv(out / "episode_detail.csv", index=False)
    agg.to_csv(out / "aggregate.csv")
    pd.DataFrame(effects).to_csv(out / "paired_effects.csv", index=False)
    pd.DataFrame(ratios).to_csv(out / "budget_matching.csv", index=False)
    pd.DataFrame(failures, columns=["episode_id", "condition", "scenario", "seed", "round", "agent", "kind", "reason", "policy", "attempts"]).to_csv(out / "decision_failures.csv", index=False)
    (out / "verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    for source in [Path(__file__).resolve(), ROOT / "tools/analyze_mechanisms.py"]:
        shutil.copy2(source, out / source.name)
    lines = ["# 强规则、字段消融与预算对齐结果", "", "数据类型：" + ("离线mock，仅工程验收" if plan["mock"] else "真实模型＋留出合成参数变体"),
        f"完成{len(df)}局，每格{plan['repeats']}个配对变体。基础调用机会相同不自动意味着实际token匹配，见budget_matching.csv。", "",
        "| 情景族 | 条件 | 损失均值 | 样本标准差 | 平均token | 平均墙钟秒 | 失败数 |", "|:---|:---|---:|---:|---:|---:|---:|"]
    for (s, c), r in agg.iterrows():
        lines.append(f"| {s} | {c} | {r.loss_mean:.6f} | {r.loss_sample_std:.6f} | {r.tokens_mean:.0f} | {r.wall_seconds_mean:.2f} | {r.failures:.0f} |")
    lines += ["", "## 预设配对比较", "", "后条件减前条件，负值表示改善；消融差为正表示移除该共享字段后损失增加。区间为未校正多重比较的描述性区间，合并按情景族分层配对重采样并等权。", "",
        "| 实验 | 对照 | 情景族 | 均值差 | 95%描述性区间 | 降低次数 |", "|:---|:---|:---|---:|:---|---:|"]
    for r in effects:
        lines.append(f"| {r['experiment']} | {r['second']}减{r['first']} | {r['scenario']} | {r['mean_delta']:+.6f} | [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | {r['negative_count']}/{r['n']} |")
    lines += ["", "本轮只在预设范围内改变参数，拓扑和事件类型仍来自三个既有情景族，不是新城市验证。规则根据旧结果启发，正式变体上没有调参。共享字段只向其他部门移除，本部门私有观测、中央全量信息和可行性工具保留。", "",
        f"正式合并收到{checks['total_tokens']}token，全部收到尝试共{checks['all_observed_tokens']}token；最终语义失败{len(failures)}次，保留后果。搜索使用公开降雨预报，不读未来冲击，CPU时间单列。模型预算比较须同时解释分步扫描、身份提示与草案累积。"]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
