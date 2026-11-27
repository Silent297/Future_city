"""Freeze 315 complete trajectories and cache 20 two-round prefixes once."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from c06.closedloop import CONTROLLERS, INCIDENTS, pressure_variant


def write_asset(out, name, data, assets):
    content = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert path.read_bytes() == content, name
    else:
        path.write_bytes(content)
    assets[name] = hashlib.sha256(content).hexdigest()


def prepare(out, mock):
    seeds = [0] if mock else list(range(16, 21))
    jobs, prefixes, assets, pressure_aliases = [], [], {}, []
    basic = {}
    for family in ["S1", "S2", "S3"]:
        base = json.loads((ROOT / f"scenarios/{family.lower()}.json").read_text(encoding="utf-8"))
        for seed in seeds:
            name = f"variants/base-{family}-{seed}.json"
            write_asset(out, name, pressure_variant(base, seed), assets)
            basic[family, seed] = name
            for c in CONTROLLERS:
                job = dict(id=f"core-{family}-{c}-{seed}", experiment="core", scenario=family, condition=c,
                           seed=seed, scenario_file=name, resource_index=1, rain_index=1)
                if family == "S3" and c != "FULL":
                    prefix = dict(id=f"prefix-S3-{c}-{seed}", experiment="prefix", scenario=family, condition=c, seed=seed, scenario_file=name)
                    prefixes.append(prefix)
                    job["prefix_id"] = prefix["id"]
                jobs.append(job)
    base = json.loads((ROOT / "scenarios/s3.json").read_text(encoding="utf-8"))
    for seed in seeds:
        for c in ["RF", "RS", "MF", "MS"]:
            for kind in INCIDENTS:
                jobs.append(dict(id=f"shock-{kind}-{c}-{seed}", experiment="shock", scenario="S3", condition=c,
                                 seed=seed, scenario_file=basic["S3", seed], incident=kind, prefix_id=f"prefix-S3-{c}-{seed}"))
        for resource_index in range(3):
            for rain_index in range(3):
                for c in ["RF", "RS", "MF", "MS"]:
                    if resource_index == rain_index == 1:
                        pressure_aliases.append(dict(id=f"core-S3-{c}-{seed}", condition=c, seed=seed,
                                                     resource_index=1, rain_index=1))
                        continue
                    name = f"variants/pressure-{resource_index}-{rain_index}-{seed}.json"
                    write_asset(out, name, pressure_variant(base, seed, resource_index, rain_index), assets)
                    jobs.append(dict(id=f"pressure-{resource_index}-{rain_index}-{c}-{seed}", experiment="pressure", scenario="S3",
                                     condition=c, seed=seed, scenario_file=name, resource_index=resource_index, rain_index=rain_index))
    random.Random(2026112704).shuffle(prefixes)
    random.Random(2026112705).shuffle(jobs)
    for job in [*prefixes, *jobs]:
        write_asset(out, f"jobs/{job['id']}.json", job, assets)
    sources = list((ROOT / "src/c06").glob("*.py")) + list((ROOT / "scenarios").glob("*.json"))
    sources += [ROOT / "tools" / n for n in ["run_closedloop.py", "run_with_api.py", "merge_runs.py"]]
    return dict(version="closedloop-v1", mock=mock, seeds=seeds, repeats=len(seeds), jobs=jobs,
                prefix_jobs=prefixes, pressure_center_aliases=pressure_aliases,
                model="mock" if mock else "deepseek-v4.1-flash-1017", thinking="disabled", temperature=0,
                max_tokens=3000, concurrency=2, decision_failure="empty", candidate_cap_per_role=2,
                final_action_cap=4, incident_round=3, scenario_source="new synthetic parameter variants, seed 16..20",
                source_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
                assets_sha256=assets)


def complete_folder(out, episode, prefix=False):
    parent = out / ("prefixes" if prefix else "parts") / episode
    for folder in sorted(parent.glob("attempt_*")):
        marker = folder / ("prefix_complete.json" if prefix else "metrics.csv")
        if not marker.exists():
            continue
        events = [json.loads(l) for l in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()]
        terminal = "prefix_end" if prefix else "episode_end"
        assert sum(e["event"] == terminal for e in events) == 1
        assert events[0]["episode_id"] == episode
        if prefix:
            assert json.loads(marker.read_text(encoding="utf-8"))["log_sha256"] == hashlib.sha256((folder / "log.jsonl").read_bytes()).hexdigest()
        else:
            with marker.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 1 and rows[0]["episode_id"] == episode
        return folder
    return None


def run_one(job, out, mock):
    prefix = job["experiment"] == "prefix"
    done = complete_folder(out, job["id"], prefix)
    if done:
        return done
    parent = out / ("prefixes" if prefix else "parts") / job["id"]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    for attempt in [1, 2]:
        folder = parent / f"attempt_{attempt}"
        if folder.exists():
            log = (folder / "process.log").read_text(encoding="utf-8") if (folder / "process.log").exists() else ""
            if "LLM request failed" not in log:
                raise RuntimeError(f"Partial non-transport attempt requires audit: {folder}")
            continue
        folder.mkdir(parents=True)
        flags = ["--job-file", str(out / f"jobs/{job['id']}.json"), "--scenario-file", str(out / job["scenario_file"]), "--out", str(folder)]
        if job.get("prefix_id"):
            source = complete_folder(out, job["prefix_id"], True)
            assert source, job["prefix_id"]
            flags += ["--parent-dir", str(source)]
        cmd = [sys.executable, "-m", "c06.closedloop", *flags]
        if mock:
            cmd.append("--mock")
        elif job["condition"] in ["MF", "MS"]:
            cmd = [sys.executable, str(ROOT / "tools/run_with_api.py"), "--module", "c06.closedloop",
                   "--model", "deepseek-v4.1-flash-1017", "--thinking", "disabled", "--max-tokens", "3000", *flags]
        print(f"starting {job['id']} attempt {attempt}", flush=True)
        with (folder / "process.log").open("w", encoding="utf-8") as f:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            print(f"completed {job['id']}", flush=True)
            return folder
        if "LLM request failed" not in (folder / "process.log").read_text(encoding="utf-8"):
            raise RuntimeError(f"Non-transport failure: {folder}")
        print(f"transport failure retained {job['id']}", flush=True)
    raise RuntimeError(f"Transport attempts exhausted: {job['id']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="closedloop_deepseek_n5")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    if not a.run_id.replace("_", "").replace("-", "").isalnum():
        p.error("invalid run-id")
    out = ROOT / "runs" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    plan = prepare(out, a.mock)
    path = out / "plan.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == plan, "Frozen plan changed"
    else:
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Frozen plan: {len(plan['jobs'])} complete trajectories, {len(plan['prefix_jobs'])} reusable two-round prefixes", flush=True)
    if not a.execute:
        print("No API requests sent.")
        return
    if (out / "manifest.json").exists():
        print("Complete manifest exists; no rerun.")
        return
    lock = out / "run.lock"
    with lock.open("x", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "owner": "codex"}, f)
    try:
        for name, digest in plan["source_sha256"].items():
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert hashlib.sha256(target.read_bytes()).hexdigest() == digest
            else:
                shutil.copy2(ROOT / name, target)
        from functools import partial
        with ThreadPoolExecutor(max_workers=2) as pool:
            prefix_sources = list(pool.map(partial(run_one, out=out, mock=a.mock), plan["prefix_jobs"]))
        print("All prefixes complete; full trajectories now run in randomized order.", flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            sources = list(pool.map(partial(run_one, out=out, mock=a.mock), plan["jobs"]))
        if (out / "metrics.csv").exists() or (out / "log.jsonl").exists():
            raise RuntimeError("Merged output exists; do not overwrite")
        with (out / "merge_process.log").open("w", encoding="utf-8") as f:
            subprocess.run([sys.executable, str(ROOT / "tools/merge_runs.py"), str(out), *(str(s) for s in sources)], stdout=f, stderr=subprocess.STDOUT, check=True)
        manifest = dict(plan, source_snapshot="source_snapshot", sources=[s.relative_to(ROOT).as_posix() for s in sources],
                        prefix_sources=[s.relative_to(ROOT).as_posix() for s in prefix_sources])
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Merged {len(sources)} complete trajectories; prefix costs stored separately.", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
