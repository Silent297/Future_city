"""Replay, information-contract audit and two prespecified factorial analyses."""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import argparse
import hashlib
import json
import random
import shutil
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c06.actions import ORDER_INDEX
from c06.analysis import bootstrap_ci, verify_metrics
from c06.agents import _forecast
from c06.decision import world_description
from c06.mechanism import CONDITIONS, catalog_entries, fixed_selection, labeled_catalog, role_view, rule_proposals
from c06.scenarios import load_scenario
from c06.simulator import Simulator
from c06.types import Action, Role

EFFECTS = {
    "E1": {
        "share_fixed": {"I1F": 1, "I0F": -1}, "share_model": {"I1M": 1, "I0M": -1},
        "model_finalizer_local": {"I0M": 1, "I0F": -1}, "model_finalizer_shared": {"I1M": 1, "I1F": -1},
        "share_main": {"I1F": .5, "I1M": .5, "I0F": -.5, "I0M": -.5},
        "model_finalizer_main": {"I0M": .5, "I1M": .5, "I0F": -.5, "I1F": -.5},
        "interaction": {"I1M": 1, "I1F": -1, "I0M": -1, "I0F": 1}},
    "E2": {
        "model_proposer_fixed": {"I1F": 1, "RR": -1}, "model_proposer_model": {"I1M": 1, "RM": -1},
        "model_finalizer_rule_proposals": {"RM": 1, "RR": -1}, "model_finalizer_model_proposals": {"I1M": 1, "I1F": -1},
        "model_proposer_main": {"I1F": .5, "I1M": .5, "RR": -.5, "RM": -.5},
        "model_finalizer_main": {"RM": .5, "I1M": .5, "RR": -.5, "I1F": -.5},
        "interaction": {"I1M": 1, "I1F": -1, "RM": -1, "RR": 1}},
}


def stratified_ci(groups):
    rng = random.Random(0)
    samples = sorted(sum(sum(rng.choice(g) for _ in g) / len(g) for g in groups) / len(groups) for _ in range(5000))
    return sum(sum(g) / len(g) for g in groups) / len(groups), samples[124], samples[4874]


def audit(run, plan, df, events):
    for name, digest in plan["source_sha256"].items():
        assert hashlib.sha256((run / "source_snapshot" / name).read_bytes()).hexdigest() == digest, name
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, f"Current replay dependency changed: {name}"
    expected = {f"{j['scenario']}-{j['condition']}-{j['seed']}" for j in plan["jobs"]}
    assert len(df) == len(expected) and set(df.episode_id) == expected
    assert Counter(e["episode_id"] for e in events if e["event"] == "episode_end") == Counter(expected)
    ok, problems = verify_metrics(run)
    assert ok, problems
    episodes = defaultdict(list)
    for e in events:
        episodes[e["episode_id"]].append(e)
    selections = view_checks = 0
    failures = Counter()
    detail = []
    for eid, es in episodes.items():
        first = es[0]
        shared, proposer, finalizer = CONDITIONS[first["condition"]]
        start = next(e["payload"] for e in es if e["event"] == "episode_start")
        assert (start["shared"], start["proposer"], start["finalizer"]) == (shared, proposer, finalizer)
        assert start["mock"] == plan["mock"] and start["decision_failure_policy"] == "empty"
        sim = Simulator(load_scenario(first["scenario"]), first["seed"])
        for rnd in range(1, 6):
            sim.begin_round(rnd)
            round_es = [e for e in es if e["round"] == rnd]
            world = world_description(sim) | {"forecast_next2": _forecast(sim.scenario, rnd, sim.seed)}
            catalog = labeled_catalog(sim)
            entries = catalog_entries(catalog)
            assert next(e["payload"]["entries"] for e in round_es if e["event"] == "catalog") == entries
            canonical = {a.proposal_id: a.to_dict() for a in catalog}
            proposals = []
            for role in Role:
                expected_view = role_view(sim, role.value, sim.seed, shared)
                observed = next(e["payload"]["view"] for e in round_es if e["event"] == "observation" and e["agent"] == role.value)
                assert observed == expected_view
                view_checks += 1
            for e in round_es:
                p = e["payload"]
                if e["event"] == "proposal":
                    assert len(p["proposals"]) <= 2
                    for action in p["proposals"]:
                        assert action == canonical[action["proposal_id"]] and action["agent"] == e["agent"]
                    proposals.extend(p["proposals"])
                if p.get("kind") == "model_call":
                    if not plan["mock"]:
                        assert e["model"] == plan["model"]
                    actual = json.loads(p["messages"][1]["content"])
                    if e["agent"] == "coordinator":
                        assert finalizer == "model" and actual["world"] == world
                    else:
                        assert proposer == "model" and "world" not in actual
                        assert actual["view"] == role_view(sim, e["agent"], sim.seed, shared)
                        assert actual["catalog"] == [a for a in entries if a["agent"] == e["agent"]]
            if proposer == "rule":
                assert proposals == [a.to_dict() for r in Role for a in rule_proposals(sim, catalog) if a.agent == r.value]
            resolution = next(e["payload"] for e in round_es if e["event"] == "resolution" and e["agent"] == "finalizer")
            decision = resolution["decision"]
            selected = decision["selected"]
            assert not decision["fallback"] and len(selected) <= 4
            assert decision["selected_ids"] == [a["proposal_id"] for a in selected]
            lookup = {a["proposal_id"]: a for a in proposals}
            assert all(a == lookup[a["proposal_id"]] for a in selected)
            assert len(set(decision["selected_ids"])) == len(selected)
            selections += len(selected)
            if finalizer == "fixed":
                fixed, skipped = fixed_selection(sim, [Action.from_dict(a) for a in proposals])
                assert selected == [a.to_dict() for a in fixed] and resolution["fixed_skipped"] == skipped
            actions = [e["payload"] for e in round_es if e["event"] == "action"]
            expected_order = sorted(selected, key=lambda a: ORDER_INDEX.get(a["action"], 99))
            assert [a["action"] for a in actions] == expected_order
            for p in actions:
                result = sim.execute_action(Action.from_dict(p["action"]))
                assert p["ok"] and result.ok and result.detail == p["detail"] and result.effect == p["effect"]
            sim.end_round()
            end = next(e["payload"] for e in round_es if e["event"] == "round_end")
            assert not end["rejected"] and end["executed"] == end["successful"] == len(selected)
            assert end["state_after"] == sim.snapshot()
        end = next(e["payload"] for e in es if e["event"] == "episode_end")
        fail = [e for e in es if e["payload"].get("kind") == "decision_failure"]
        assert end["decision_failures"] == len(fail)
        failures[first["condition"]] += len(fail)
        detail.append({"episode_id": eid, "calls": end["model_calls"], "corrections": end["corrections"],
                       "decision_failures": len(fail), "logical_decisions": sum(e["payload"].get("kind") == "model_call" and e["payload"]["attempt"] == 0 for e in es),
                       "equal_weight_loss": sum(end["metrics"]["loss_components"].values()) / 5,
                       **end["metrics"]["raw"]})
    return {"episodes": len(df), "replay_ok": True, "canonical_selections_verified": selections,
            "role_views_verified": view_checks, "semantic_failures": dict(failures), "mock": plan["mock"]}, pd.DataFrame(detail)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    args = p.parse_args()
    run = args.runs.resolve()
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert all(manifest[k] == v for k, v in plan.items())
    df = pd.read_csv(run / "metrics.csv")
    events = [json.loads(l) for l in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    checks, detail = audit(run, plan, df, events)
    detail = df.merge(detail, on="episode_id", validate="one_to_one")
    detail["total_tokens"] = detail.tokens_in + detail.tokens_out
    checks.update(tokens_in=int(df.tokens_in.sum()), tokens_out=int(df.tokens_out.sum()))
    calls = [e for e in events if e["payload"].get("kind") == "model_call"]
    checks["model_calls"] = len(calls)
    assert int(detail.calls.sum()) == len(calls)
    assert checks["tokens_in"] == sum(e["tokens_in"] for e in calls)
    assert checks["tokens_out"] == sum(e["tokens_out"] for e in calls)
    used = {(ROOT / s).resolve() for s in manifest["sources"]}
    abandoned = []
    for folder in (run / "parts").glob("*/attempt_*"):
        if folder.resolve() in used:
            continue
        received_in = received_out = 0
        if (folder / "log.jsonl").exists():
            for line in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                if event["payload"].get("kind") == "model_call":
                    received_in += event["tokens_in"]
                    received_out += event["tokens_out"]
        abandoned.append({"attempt": folder.relative_to(run).as_posix(), "tokens_in": received_in, "tokens_out": received_out})
    checks["abandoned_transport_attempts"] = abandoned
    checks["observed_total_tokens"] = checks["tokens_in"] + checks["tokens_out"] + sum(a["tokens_in"] + a["tokens_out"] for a in abandoned)
    agg = detail.groupby(["scenario", "condition"]).agg(n=("loss", "size"), loss_mean=("loss", "mean"),
            loss_sample_std=("loss", "std"), tokens_mean=("total_tokens", "mean"), calls=("calls", "sum"),
            logical_decisions=("logical_decisions", "sum"), api_latency_ms_mean=("latency_ms", "mean"),
            corrections=("corrections", "sum"), failures=("decision_failures", "sum"),
            moved_mean=("evacuated", "mean"), trapped_mean=("final_trapped", "mean"), outage_mean=("critical_outage_rounds_x", "mean"),
            equal_weight_mean=("equal_weight_loss", "mean"))
    effects = []
    for experiment, definitions in EFFECTS.items():
        for effect, coefficients in definitions.items():
            groups = []
            for scenario in ("S1", "S2", "S3"):
                pivot = df[df.scenario == scenario].pivot(index="seed", columns="condition", values="loss").sort_index()
                delta = sum(pivot[c] * w for c, w in coefficients.items()).tolist()
                groups.append(delta)
                mean, low, high = bootstrap_ci(delta, n_boot=5000)
                effects.append(dict(experiment=experiment, effect=effect, coefficients=json.dumps(coefficients), scenario=scenario, n=len(delta), mean_delta=mean,
                                    ci_low=low, ci_high=high, negative_count=sum(v < 0 for v in delta), deltas=json.dumps(delta)))
            mean, low, high = stratified_ci(groups)
            values = [v for g in groups for v in g]
            effects.append(dict(experiment=experiment, effect=effect, coefficients=json.dumps(coefficients), scenario="fixed_scenarios_pooled", n=len(values),
                                mean_delta=mean, ci_low=low, ci_high=high, negative_count=sum(v < 0 for v in values), deltas=json.dumps(values)))
    out = run / "analysis"
    if out.exists():
        backup = run / "_work/backup" / f"analysis.{datetime.now():%Y%m%d-%H%M%S%f}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(out, backup)
    out.mkdir(exist_ok=True)
    detail.to_csv(out / "episode_detail.csv", index=False)
    agg.to_csv(out / "aggregate.csv")
    call_data = pd.DataFrame([{k: e[k] for k in ("condition", "scenario", "agent", "tokens_in", "tokens_out", "latency_ms")} for e in calls])
    if not call_data.empty:
        call_data.groupby(["scenario", "condition", "agent"]).agg(
            calls=("agent", "size"), tokens_in=("tokens_in", "sum"), tokens_out=("tokens_out", "sum"),
            api_latency_ms=("latency_ms", "sum")).to_csv(out / "stage_usage.csv")
    pd.DataFrame(effects).to_csv(out / "factorial_effects.csv", index=False)
    failure_rows = [{"episode_id": e["episode_id"], "condition": e["condition"], "scenario": e["scenario"],
                     "seed": e["seed"], "round": e["round"], "agent": e["agent"], **e["payload"]}
                    for e in events if e["payload"].get("kind") == "decision_failure"]
    pd.DataFrame(failure_rows, columns=["episode_id", "condition", "scenario", "seed", "round", "agent", "kind", "reason", "policy", "attempts"]).to_csv(out / "decision_failures.csv", index=False)
    (out / "verification.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    analysis_files = [Path(__file__).resolve(), ROOT / "tools/plot_mechanisms.py"]
    for source in analysis_files:
        shutil.copy2(source, out / source.name)
    (out / "analysis_sources.json").write_text(json.dumps(
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in analysis_files}, indent=2), encoding="utf-8")
    lines = ["# 实验1与2结果", "", "数据类型：" + ("离线mock，仅为工程验收。" if plan["mock"] else "真实模型固定网格。"),
             f"覆盖{len(df)}局，每格{plan['repeats']}次。负损失差表示改善，区间为描述性，未作多重比较校正。", "",
             "实验1仅改变部门是否读取跨部门态势，公共资源、合法动作服务保留，协调者信息不变。实验2比较对齐接口后的规则与模型提案/定稿，RR不等于旧版R。I1F和I1M为两实验共用样本，不能当作独立重复。", "",
             "| 情景 | 条件 | 损失均值 | 样本标准差 | 平均token | 最终失败数 |", "|:---|:---|---:|---:|---:|---:|"]
    for (s, c), r in agg.iterrows():
        lines.append(f"| {s} | {c} | {r.loss_mean:.6f} | {r.loss_sample_std:.6f} | {r.tokens_mean:.0f} | {r.failures:.0f} |")
    lines += ["", "## 预设因素比较", "", "主效应为另一因素两个水平下差值的平均；interaction为差分中的差分，负值表示两个因素组合的损失差更偏向改善，不代表单独条件本身最优。", "",
              "| 实验 | 效应 | 情景 | 均值差 | 95%描述性区间 | 负差值数 |", "|:---|:---|:---|---:|:---|---:|"]
    for r in effects:
        lines.append(f"| {r['experiment']} | {r['effect']} | {r['scenario']} | {r['mean_delta']:+.6f} | [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | {r['negative_count']}/{r['n']} |")
    lines += ["", f"收到模型调用{len(calls)}次，正式合并token为{checks['tokens_in'] + checks['tokens_out']}，全部已收尝试token为{checks['observed_total_tokens']}。客户端未收响应的计费仍需服务端账单核对。", "",
              "完整覆盖、信息可见性、规范动作传递与状态/指标重放通过。语义失败后果计入损失。定稿方式包含调用开销差异，尚不能识别纯组织效应；本轮不承担预算匹配实验。固定三情景与n=5限制泛化。",
              "", "逐局、人数与设施指标见episode_detail.csv，等权重算见aggregate.csv。不得仅根据有利条件或置信区间选择论文结论。"]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
