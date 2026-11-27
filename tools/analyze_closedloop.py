"""Variant/incident replay, prefix cost deduplication and prespecified analyses."""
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
from c06.closedloop import CONTROLLERS, candidate_search, decision_world, inject_incident
from c06.decision import validate_plan
from c06.mechanism import catalog_entries, fixed_selection, labeled_catalog, rule_proposals
from c06.robustness import search_selection
from c06.runner import metric_row
from c06.scenarios import parse_scenario
from c06.simulator import Simulator
from c06.types import Action, Role
from c06.analysis import bootstrap_ci
from analyze_mechanisms import stratified_ci

CORE_EFFECTS = {
    "model_proposals_fixed": {"MF": 1, "RF": -1}, "model_proposals_search": {"MS": 1, "RS": -1},
    "search_rule_proposals": {"RS": 1, "RF": -1}, "search_model_proposals": {"MS": 1, "MF": -1},
    "model_proposal_main": {"MF": .5, "MS": .5, "RF": -.5, "RS": -.5},
    "search_main": {"RS": .5, "MS": .5, "RF": -.5, "MF": -.5},
    "interaction": {"MS": 1, "MF": -1, "RS": -1, "RF": 1},
    "hybrid_minus_full_search": {"MS": 1, "FULL": -1},
    "restricted_minus_full_search": {"RS": 1, "FULL": -1},
}


def read_events(folder):
    return [json.loads(l) for l in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def audit_one(job, events, run, plan, parents):
    start = events[0]["payload"]
    assert events[0]["event"] == "episode_start" and start["job"] == job
    assert start["mock"] == plan["mock"] and start["decision_failure_policy"] == "empty"
    data = json.loads((run / job["scenario_file"]).read_text(encoding="utf-8"))
    assert start["scenario_data"] == data
    sim = Simulator(parse_scenario(data), job["seed"])
    c = job["condition"]
    proposer, finalizer = CONTROLLERS[c]
    parent = parents.get(job.get("prefix_id"))
    if parent:
        assert parent["job"]["seed"] == job["seed"] and parent["job"]["condition"] == c
        assert start["parent_log_sha256"] == parent["sha256"]
        assert start["parent_episode"] == parent["job"]["id"]
        assert parent["events"][0]["payload"]["scenario_data"] == data
    else:
        assert not start["parent_episode"] and not start["parent_log_sha256"]
    rounds, actions_table, flows, failures = [], [], [], []
    verified = base_calls = 0
    for rnd in range(1, 3 if job["experiment"] == "prefix" else 6):
        sim.begin_round(rnd)
        subset = [e for e in events if e["round"] == rnd]
        incident = inject_incident(sim, job.get("incident", "none")) if job["experiment"] == "shock" and rnd == 3 else None
        if incident is not None:
            assert next(e["payload"] for e in subset if e["event"] == "incident") == incident
        world = decision_world(sim, job["seed"])
        catalog = labeled_catalog(sim)
        canonical = {a.proposal_id: a.to_dict() for a in catalog}
        observation = next(e["payload"] for e in subset if e["event"] == "observation")
        assert observation == {"world": world, "catalog": catalog_entries(catalog)}
        decision = next(e["payload"] for e in subset if e["event"] == "resolution" and e["agent"] == "finalizer")
        proposals = decision["proposals"]
        selected = decision["selected"]
        assert not decision["fallback"] and len(selected) <= 4
        assert decision["selected_ids"] == [a["proposal_id"] for a in selected]
        assert len(set(decision["selected_ids"])) == len(selected)
        assert all(a == canonical[a["proposal_id"]] for a in proposals)
        lookup = {a["proposal_id"]: a for a in proposals}
        assert all(a == lookup[a["proposal_id"]] for a in selected)
        if c != "FULL":
            assert len(proposals) <= 8 and all(sum(a["agent"] == r.value for a in proposals) <= 2 for r in Role)
        calls = [e for e in subset if e["payload"].get("kind") == "model_call"]
        reuse = parent is not None and rnd <= 2
        if reuse:
            assert not calls
            source = next(e["payload"] for e in parent["events"] if e["round"] == rnd and e["event"] == "resolution" and e["agent"] == "finalizer")
            assert proposals == source["proposals"] and selected == source["selected"]
            record = next(e["payload"] for e in subset if e["event"] == "prefix_reuse")
            assert record["source_log_sha256"] == parent["sha256"] and record["charged_model_calls"] == 0
        else:
            initial = [e for e in calls if e["payload"]["attempt"] == 0]
            assert len(initial) == (4 if proposer == "model" else 0)
            base_calls += len(initial)
            if proposer == "rule":
                assert proposals == [a.to_dict() for a in rule_proposals(sim, catalog)]
            elif proposer == "full":
                assert proposals == [a.to_dict() for a in catalog]
            else:
                props = [e for e in subset if e["event"] == "proposal"]
                assert [e["agent"] for e in props] == [r.value for r in Role]
                assert all(all(a["agent"] == e["agent"] for a in e["payload"]["proposals"]) for e in props)
                assert [a for e in props for a in e["payload"]["proposals"]] == proposals
                for e in calls:
                    assert e["agent"] in [r.value for r in Role]
                    if not plan["mock"]:
                        assert e["model"] == plan["model"]
                    payload = json.loads(e["payload"]["messages"][1]["content"])
                    visible_incident = incident if incident and incident["kind"] != "none" else None
                    assert payload == {"world": world, "incident": visible_incident,
                                       "catalog": catalog_entries([a for a in catalog if a.agent == e["agent"]])}
            if c == "FULL":
                expected, diagnostics = search_selection(sim, catalog, job["seed"])
                assert selected == [a.to_dict() for a in expected] and decision["diagnostics"] == diagnostics
            elif finalizer == "fixed":
                expected, skipped = fixed_selection(sim, [Action.from_dict(a) for a in proposals])
                assert selected == [a.to_dict() for a in expected] and decision["diagnostics"] == {"fixed_skipped": skipped}
            else:
                expected, diagnostics = candidate_search(sim, [Action.from_dict(a) for a in proposals], job["seed"])
                assert selected == [a.to_dict() for a in expected] and decision["diagnostics"] == diagnostics
        assert not validate_plan(sim, [Action.from_dict(a) for a in selected])
        action_events = [e["payload"] for e in subset if e["event"] == "action"]
        assert [e["action"] for e in action_events] == sorted(selected, key=lambda a: ORDER_INDEX.get(a["action"], 99))
        for p in action_events:
            result = sim.execute_action(Action.from_dict(p["action"]))
            assert p["ok"] and result.ok and result.effect == p["effect"]
            actions_table.append(dict(episode_id=job["id"], experiment=job["experiment"], condition=c, seed=job["seed"],
                                      round=rnd, prefix_reused=reuse, **p["action"]))
            verified += 1
        bookkeeping = sim.end_round()
        end = next(e["payload"] for e in subset if e["event"] == "round_end")
        assert end["state_after"] == sim.snapshot() and end["bookkeeping"] == bookkeeping and end["metrics"] == sim.metrics()
        assert end["executed"] == len(selected)
        if reuse:
            reference = next(e["payload"]["state_after"] for e in parent["events"] if e["round"] == rnd and e["event"] == "round_end")
            assert sim.snapshot() == reference
        rounds.append(dict(episode_id=job["id"], experiment=job["experiment"], condition=c, scenario=job["scenario"], seed=job["seed"],
                           round=rnd, trapped=sim.metrics()["raw"]["final_trapped"], moved=sim.metrics()["raw"]["evacuated"],
                           critical_down=bookkeeping["critical_down"], loss=sim.metrics()["loss"],
                           pumps=sim.state.resources.pumps, rescue_teams=sim.state.resources.rescue_teams,
                           incident=job.get("incident", "none"), realized_incident_units=incident["realized_units"] if incident else 0))
        for role in Role:
            proposed = sum(a["agent"] == role.value for a in proposals)
            chosen = sum(a["agent"] == role.value for a in selected)
            flows.append(dict(episode_id=job["id"], experiment=job["experiment"], condition=c, round=rnd, role=role.value,
                              proposed=proposed, selected=chosen, not_selected=proposed-chosen, prefix_reused=reuse))
    terminal = "prefix_end" if job["experiment"] == "prefix" else "episode_end"
    end = next(e["payload"] for e in events if e["event"] == terminal)
    model_calls = [e for e in events if e["payload"].get("kind") == "model_call"]
    fail_events = [e for e in events if e["payload"].get("kind") == "decision_failure"]
    assert end["calls"] == len(model_calls) and end["failures"] == len(fail_events)
    assert end["corrections"] == sum(e["payload"]["attempt"] == 1 for e in model_calls)
    usage = [sum(e[k] for e in model_calls) for k in ["tokens_in", "tokens_out", "latency_ms"]]
    prefix_tokens = parent["detail"]["charged_tokens"] if parent else 0
    prefix_failures = parent["detail"]["new_failures"] if parent else 0
    assert end["charged_tokens"] == sum(usage[:2])
    assert end["reused_prefix_tokens"] == prefix_tokens and start["reused_prefix_tokens"] == prefix_tokens
    assert end["trajectory_tokens_including_reused_prefix"] == sum(usage[:2]) + prefix_tokens
    detail = dict(episode_id=job["id"], experiment=job["experiment"], condition=c, scenario=job["scenario"], seed=job["seed"],
                  incident=job.get("incident", "none"), resource_index=job.get("resource_index", 1), rain_index=job.get("rain_index", 1),
                  prefix_id=job.get("prefix_id", ""), calls=len(model_calls), base_calls=base_calls,
                  new_failures=len(fail_events), trajectory_failures=len(fail_events)+prefix_failures,
                  charged_tokens=sum(usage[:2]), trajectory_tokens=sum(usage[:2])+prefix_tokens,
                  wall_seconds=end["wall_seconds"], equal_weight_loss=sum(sim.metrics()["loss_components"].values()) / 5)
    for e in fail_events:
        failures.append(dict(episode_id=job["id"], condition=c, round=e["round"], agent=e["agent"], **e["payload"]))
    replay = metric_row(job["id"], c, job["scenario"], job["seed"], sim, 0, 0, 0, *usage)
    return dict(detail=detail, replay=replay, rounds=rounds, actions=actions_table, flows=flows, failures=failures,
                verified_actions=verified, terminal=end)


def effect_record(experiment, effect, family, values):
    mean, low, high = bootstrap_ci(values, n_boot=5000)
    return dict(experiment=experiment, effect=effect, family=family, n=len(values), mean_delta=mean, ci_low=low, ci_high=high,
                negative_count=sum(v < 0 for v in values), deltas=json.dumps(values))


def analyze_tables(plan, detail, round_data):
    core = detail[detail.experiment == "core"]
    effects = []
    for effect, coefficients in CORE_EFFECTS.items():
        groups = []
        for family in ["S1", "S2", "S3"]:
            part = core[core.scenario == family].pivot(index="seed", columns="condition", values="loss").sort_index()
            values = sum(part[c]*w for c, w in coefficients.items()).tolist()
            groups.append(values)
            effects.append(effect_record("core", effect, family, values))
        mean, low, high = stratified_ci(groups)
        values = [v for g in groups for v in g]
        effects.append(dict(experiment="core", effect=effect, family="fixed_families_pooled", n=len(values), mean_delta=mean,
                            ci_low=low, ci_high=high, negative_count=sum(v < 0 for v in values), deltas=json.dumps(values)))
    shock = detail[detail.experiment == "shock"]
    pairs = []
    controls = []
    for c in ["RF", "RS", "MF", "MS"]:
        for seed in plan["seeds"]:
            control = shock[(shock.condition == c) & (shock.seed == seed) & (shock.incident == "none")].iloc[0]
            reference = round_data[round_data.episode_id == control.episode_id].set_index("round")
            base = core[(core.scenario == "S3") & (core.condition == c) & (core.seed == seed)].iloc[0]
            controls.append(dict(condition=c, seed=seed, core_id=base.episode_id, none_id=control.episode_id,
                                 repeat_delta=control.loss-base.loss, core_loss=base.loss, none_loss=control.loss))
            for kind in ["road", "pump", "demand"]:
                case = shock[(shock.condition == c) & (shock.seed == seed) & (shock.incident == kind)].iloc[0]
                trajectory = round_data[round_data.episode_id == case.episode_id].set_index("round")
                stable = [r for r in [3,4,5] if all(trajectory.loc[t].trapped <= reference.loc[t].trapped and
                          trajectory.loc[t].critical_down <= reference.loc[t].critical_down for t in range(r,6))]
                pairs.append(dict(condition=c, seed=seed, incident=kind, episode_id=case.episode_id, none_id=control.episode_id,
                                  loss_delta=case.loss-control.loss,
                                  excess_trapped_person_minutes=sum(trajectory.loc[r].trapped-reference.loc[r].trapped for r in [3,4,5])*15,
                                  excess_critical_rounds=sum(trajectory.loc[r].critical_down-reference.loc[r].critical_down for r in [3,4,5]),
                                  recovery_minutes=(stable[0]-2)*15 if stable else None, recovery_censored=not bool(stable),
                                  realized_units=trajectory.loc[3].realized_incident_units))
    shock_pairs = pd.DataFrame(pairs)
    shock_effects = []
    for (c, kind), group in shock_pairs.groupby(["condition","incident"]):
        record = effect_record("shock", f"{c}:{kind}-none", "S3", group.loss_delta.tolist())
        record.update(condition=c, incident=kind, recovered=int((~group.recovery_censored).sum()),
                      excess_person_minutes_mean=float(group.excess_trapped_person_minutes.mean()),
                      zero_magnitude_count=int((group.realized_units==0).sum()))
        shock_effects.append(record)
    pressure_ids = set(detail[detail.experiment == "pressure"].episode_id) | {j["id"] for j in plan["pressure_center_aliases"]}
    pressure = detail[detail.episode_id.isin(pressure_ids)].copy()
    assert len(pressure) == 9*4*len(plan["seeds"])
    pressure_effects = []
    for (ri, wi), group in pressure.groupby(["resource_index","rain_index"]):
        pivot = group.pivot(index="seed", columns="condition", values="loss").sort_index()
        for first, second in [("RF","MF"),("RS","MS"),("MF","MS"),("RF","RS")]:
            record = effect_record("pressure", f"{second}-{first}", "S3", (pivot[second]-pivot[first]).tolist())
            record.update(resource_index=ri,rain_index=wi,first=first,second=second)
            pressure_effects.append(record)
    cells = pressure.groupby(["resource_index","rain_index","condition"]).agg(n=("loss","size"),loss_mean=("loss","mean"),
             loss_sample_std=("loss","std"),token_mean=("trajectory_tokens","mean"),wall_seconds_mean=("wall_seconds","mean"))
    return dict(core_effects=pd.DataFrame(effects),shock_pairs=shock_pairs,shock_effects=pd.DataFrame(shock_effects),
                control_repeatability=pd.DataFrame(controls),pressure_trajectories=pressure,pressure_cells=cells,
                pressure_effects=pd.DataFrame(pressure_effects))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    a = p.parse_args()
    run = a.runs.resolve()
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert all(manifest[k] == v for k,v in plan.items())
    for name,digest in plan["source_sha256"].items():
        assert hashlib.sha256((run / "source_snapshot" / name).read_bytes()).hexdigest() == digest, name
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    for name,digest in plan["assets_sha256"].items():
        assert hashlib.sha256((run / name).read_bytes()).hexdigest() == digest, name
    df = pd.read_csv(run / "metrics.csv")
    expected = {j["id"]:j for j in plan["jobs"]}
    assert len(df)==len(expected) and set(df.episode_id)==set(expected)
    events = [json.loads(l) for l in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert Counter(e["episode_id"] for e in events if e["event"]=="episode_end") == Counter(expected.keys())
    parents = {}
    results = []
    for path in manifest["prefix_sources"]:
        folder = ROOT / path
        es = read_events(folder)
        job = es[0]["payload"]["job"]
        assert job in plan["prefix_jobs"]
        result = audit_one(job,es,run,plan,{})
        parents[job["id"]] = dict(job=job,events=es,sha256=hashlib.sha256((folder / "log.jsonl").read_bytes()).hexdigest(),
                                  detail=result["detail"])
        results.append(result)
    assert len(parents)==len(plan["prefix_jobs"])
    grouped = defaultdict(list)
    for e in events:grouped[e["episode_id"]].append(e)
    for eid,es in grouped.items():
        result = audit_one(expected[eid],es,run,plan,parents)
        stored = df[df.episode_id==eid].iloc[0]
        for key,value in result["replay"].items():
            if key in ["episode_id","condition","scenario"]:assert stored[key]==value
            else:assert abs(float(stored[key])-float(value))<1e-6,(eid,key)
        results.append(result)
    details = pd.DataFrame([r["detail"] for r in results])
    detail = df.merge(details.drop(columns=["condition","scenario","seed"]),on="episode_id",validate="one_to_one")
    round_data = pd.DataFrame([row for r in results for row in r["rounds"] if row["experiment"]!="prefix"])
    actions = pd.DataFrame([row for r in results for row in r["actions"] if row["experiment"]!="prefix"])
    flows = pd.DataFrame([row for r in results for row in r["flows"] if row["experiment"]!="prefix"])
    analysis = analyze_tables(plan,detail,round_data)
    out = run / "analysis"
    if out.exists():
        backup = run / "_work/backup" / f"analysis.{datetime.now():%Y%m%d-%H%M%S%f}"
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(out,backup)
    out.mkdir(exist_ok=True)
    for name,table in dict(episode_detail=detail,round_metrics=round_data,actions=actions,flows=flows,
                          prefix_costs=details[details.experiment=="prefix"],**analysis).items():
        table.to_csv(out / f"{name}.csv",index=name=="pressure_cells")
    failures = [row for r in results for row in r["failures"]]
    pd.DataFrame(failures,columns=["episode_id","condition","round","agent","kind","reason","policy","attempts"]).to_csv(out/"decision_failures.csv",index=False)
    checks = dict(complete_trajectories=len(df),prefixes=len(parents),replay_ok=True,unique_charged_tokens=int(details.charged_tokens.sum()),
                  unique_model_calls=int(details.calls.sum()),unique_base_calls=int(details.base_calls.sum()),
                  unique_semantic_failures=len(failures),canonical_actions_checked=sum(r["verified_actions"] for r in results),
                  prefix_equality_verified=True,pressure_center_aliases=len(plan["pressure_center_aliases"]),mock=plan["mock"])
    # Abandoned transport attempts are separate from semantic failures.
    used={(ROOT/x).resolve() for x in manifest["sources"]+manifest["prefix_sources"]}
    abandoned=[]
    for where in ["parts","prefixes"]:
        for folder in (run/where).glob("*/attempt_*"):
            if folder.resolve() in used:continue
            es=read_events(folder) if (folder/"log.jsonl").exists() else []
            abandoned.append(dict(attempt=folder.relative_to(run).as_posix(),received_tokens=sum(e["tokens_in"]+e["tokens_out"] for e in es if e["payload"].get("kind")=="model_call")))
    checks["abandoned_attempts"]=abandoned
    checks["all_received_tokens"]=checks["unique_charged_tokens"]+sum(x["received_tokens"] for x in abandoned)
    (out/"verification.json").write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding="utf-8")
    core=detail[detail.experiment=="core"].groupby(["scenario","condition"]).agg(n=("loss","size"),loss_mean=("loss","mean"),
         loss_sample_std=("loss","std"),tokens_mean=("trajectory_tokens","mean"),new_failures=("new_failures","sum"))
    core.to_csv(out/"core_aggregate.csv")
    for name in ["analyze_closedloop.py","analyze_mechanisms.py"]:shutil.copy2(ROOT/"tools"/name,out/name)
    lines=["# 闭环协作、突发恢复与压力边界", "", "数据类型："+("离线mock，仅验收" if plan["mock"] else "真实模型与确定性代码策略"),
           f"完整轨迹{len(df)}条，共用两轮前缀{len(parents)}个；前缀及中心复用不算独立重复。", "",
           f"独一份实际收到token {checks['all_received_tokens']}，模型请求{checks['unique_model_calls']}次，最终语义失败{len(failures)}次均保留。", "",
           "## 核心因素的合并差值", "", "负值表示损失降低；区间为描述性，未校正多重比较。", "",
           "| 效应 | 均值差 | 描述性95%区间 | 负差次数 |","|:---|---:|:---|---:|"]
    for _,r in analysis["core_effects"].query("family=='fixed_families_pooled'").iterrows():
        lines.append(f"| {r.effect} | {r.mean_delta:+.6f} | [{r.ci_low:+.6f},{r.ci_high:+.6f}] | {r.negative_count}/{r.n} |")
    lines += ["", "## 冲击分支", "", "冲击减同前缀NONE；恢复是回到配对NONE水平并维持到观察期末，未观察到者右删失，不按45分钟伪造恢复。", "",
              "| 条件 | 事件 | 损失差 | 描述性区间 | 观察到恢复 | 零幅度处理数 |","|:---|:---|---:|:---|---:|---:|"]
    for _,r in analysis["shock_effects"].iterrows():
        lines.append(f"| {r.condition} | {r.incident} | {r.mean_delta:+.6f} | [{r.ci_low:+.6f},{r.ci_high:+.6f}] | {r.recovered}/{r.n} | {r.zero_magnitude_count} |")
    lines += ["", "压力表、配对差、逐轮人数/设施/资源、真实动作流和成本见同目录CSV。没有把模型未输出的解释当成原始对话。搜索使用近似预测及安全后续策略，不是全局最优或未来事故oracle。模型条件开销含候选生成，不能把搜索工具收益全部归为模型收益。"]
    (out/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(checks,ensure_ascii=False,indent=2))


if __name__ == "__main__":main()
