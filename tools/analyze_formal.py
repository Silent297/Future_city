"""Audit every planned outcome and summarize paired effects without outcome filtering."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import math
import sys
import random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from c06.analysis import load_metrics, verify_metrics, bootstrap_ci
import pandas as pd


def stratified_paired_ci(groups, n_boot=5000):
    """Keep the preselected scenarios equally weighted in every resample."""
    means = [sum(values)/len(values) for values in groups]
    rng = random.Random(0)
    samples = []
    for _ in range(n_boot):
        scenario_means = [
            sum(values[rng.randrange(len(values))] for _ in values)/len(values)
            for values in groups
        ]
        samples.append(sum(scenario_means)/len(scenario_means))
    samples.sort()
    return sum(means)/len(means), samples[int(.025*(n_boot-1))], samples[int(.975*(n_boot-1))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    run = args.runs.resolve()
    manifest = json.loads((run/"manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((run/"plan.json").read_text(encoding="utf-8"))
    assert all(manifest[key] == value for key, value in plan.items())
    for name, digest in manifest["source_sha256"].items():
        assert hashlib.sha256((run/manifest["source_snapshot"]/name).read_bytes()).hexdigest() == digest, name
    expected = {f"{j['scenario']}-{j['condition']}-{j['seed']}" for j in plan["jobs"]}
    df = load_metrics(run)
    assert len(df) == len(expected) and set(df.episode_id) == expected
    assert all(math.isfinite(x) and 0 <= x <= 1 for x in df.loss)
    events = [json.loads(line) for line in (run/"log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert Counter(e["episode_id"] for e in events if e["event"] == "episode_end") == Counter(expected)
    starts = [e for e in events if e["event"] == "episode_start"]
    assert len(starts) == len(expected)
    assert all(e["payload"]["decision_failure_policy"] == "empty" for e in starts)
    replay, problems = verify_metrics(run)
    assert replay, problems
    failures = Counter()
    affected_episodes = set()
    lookup = {}
    selected_count = 0
    for e in events:
        p = e["payload"]
        if e["event"] == "proposal":
            for action in p.get("proposals", []):
                lookup[(e["episode_id"], e["round"], action["proposal_id"])] = action
        if (e["event"] == "resolution" and e["agent"] == "coordinator"
                and p.get("kind") != "decision_failure"):
            decision = p["decision"]
            assert decision["fallback"] is False
            assert decision["selected_ids"] == [a["proposal_id"] for a in decision["selected"]]
            for action in decision["selected"]:
                assert action == lookup[(e["episode_id"], e["round"], action["proposal_id"])]
                selected_count += 1
        if p.get("kind") == "decision_failure":
            assert p["policy"] == "empty"
            failures[e["condition"]] += 1
            affected_episodes.add(e["episode_id"])
        if e["event"] == "round_end":
            assert len(p["selected"]) == p["executed"] + len(p["rejected"])
            if e["condition"] != "R" and not plan["mock"]:
                assert not p["rejected"] and p["executed"] == p["successful"]
    for e in events:
        if e["event"] == "episode_end":
            count = sum(x["episode_id"] == e["episode_id"] and x["payload"].get("kind") == "decision_failure" for x in events)
            assert e["payload"]["decision_failures"] == count
    records = []
    for first, second in (("S", "M2"), ("M2", "M3"), ("S", "M3"), ("R", "M3")):
        all_deltas = []
        scenario_deltas = []
        for scenario in ("S1", "S2", "S3"):
            part = df[df.scenario == scenario].pivot(index="seed", columns="condition", values="loss").sort_index()
            delta = (part[second]-part[first]).tolist()
            all_deltas.extend(delta)
            scenario_deltas.append(delta)
            mean, low, high = bootstrap_ci(delta, n_boot=5000)
            records.append({"scenario": scenario, "first": first, "second": second,
                            "n": len(delta), "mean_delta": mean, "ci_low": low, "ci_high": high,
                            "negative_count": sum(x < 0 for x in delta), "deltas": json.dumps(delta)})
        mean, low, high = stratified_paired_ci(scenario_deltas)
        records.append({"scenario": "fixed_scenarios_pooled", "first": first, "second": second,
                        "n": len(all_deltas), "mean_delta": mean, "ci_low": low, "ci_high": high,
                        "negative_count": sum(x < 0 for x in all_deltas), "deltas": json.dumps(all_deltas)})
    out = run/"analysis"
    out.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(out/"paired_effects.csv", index=False)
    agg = df.groupby(["scenario","condition"]).agg(
        n=("loss","size"), loss_mean=("loss","mean"), loss_sample_std=("loss","std"),
        input_mean=("tokens_in","mean"), output_mean=("tokens_out","mean"))
    agg.to_csv(out/"formal_aggregate.csv")
    audit = {"episodes": len(df), "expected_episodes": len(expected), "replay_ok": replay,
             "semantic_decision_failures": dict(failures), "episodes_with_semantic_failures": sorted(affected_episodes),
             "canonical_selections_verified": selected_count, "mock": plan["mock"],
             "tokens_in": int(df.tokens_in.sum()), "tokens_out": int(df.tokens_out.sum())}
    (out/"formal_verification.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 固定网格正式实验汇总", "",
             f"完成 {len(df)} 局。离线 mock 状态为 {plan['mock']}。每个预先指定编号都进入分析。",
             "差值为后条件减前条件，负值表示损失降低。合并区间在三个预设情景内分层重采样并保持等权，小样本限制单独保留。",
             "", "| 情景 | 对照 | 平均差 | 重采样区间 | 损失降低次数 |",
             "|:---|:---|---:|:---|---:|"]
    for r in records:
        lines.append(f"| {r['scenario']} | {r['second']} 减 {r['first']} | {r['mean_delta']:+.6f} | [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}] | {r['negative_count']}/{r['n']} |")
    lines += ["", f"语义失败决策数为 {dict(failures)}，涉及 {len(affected_episodes)} 局。这些局保留在结果中。",
              "所有结论都需结合逐局差值、失败率和 token 判断。离线结果用于流程验收，不能证明模型效果。"]
    (out/"formal_results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
