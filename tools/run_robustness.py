"""Fixed held-out benchmark for stronger rules, shared fields and call budgets."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import partial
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
from c06.robustness import CONDITIONS, generate_variant


def prepare(out, mock):
    seeds = [0] if mock else list(range(11, 16))
    assets = {}
    for scenario in ["S1", "S2", "S3"]:
        base = json.loads((ROOT / f"scenarios/{scenario.lower()}.json").read_text(encoding="utf-8"))
        for seed in [0, *[s for s in seeds if s != 0]]:
            data = generate_variant(base, seed)
            name = f"variants/{'development' if seed == 0 else 'test'}/{scenario}-{seed}.json"
            content = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            path = out / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                assert path.read_bytes() == content, name
            else:
                path.write_bytes(content)
            assets[name] = hashlib.sha256(content).hexdigest()
    files = list((ROOT / "src/c06").glob("*.py")) + list((ROOT / "scenarios").glob("*.json"))
    files += [ROOT / "tools" / n for n in ["run_robustness.py", "run_with_api.py", "merge_runs.py"]]
    jobs = [{"scenario": s, "condition": c, "seed": seed,
             "scenario_file": f"variants/{'development' if seed == 0 else 'test'}/{s}-{seed}.json"}
            for s in ["S1", "S2", "S3"] for c in CONDITIONS for seed in seeds]
    random.Random(2026112703).shuffle(jobs)
    return {"version": "robustness-v1", "mock": mock, "model": "mock" if mock else "deepseek-v4.1-flash-1017",
            "thinking": "disabled", "temperature": 0, "max_tokens": 3000, "concurrency": 2,
            "repeats": len(seeds), "seeds": seeds, "jobs": jobs, "assets_sha256": assets,
            "search": {"beam_width": 3, "depth": 4, "shortlist": 24, "forecast_horizon": 2},
            "matching": {"MULTI_base_calls": 25, "SINGLE5_base_calls": 25, "SINGLE1_base_calls": 5,
                         "token_ratio_acceptance": [.9, 1.1], "no_adaptive_budget_retuning": True},
            "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}}


def run_one(job, out, mock):
    episode = f"{job['scenario']}-{job['condition']}-{job['seed']}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    for attempt in [1, 2]:
        folder = out / "parts" / episode / f"attempt_{attempt}"
        if (folder / "metrics.csv").exists():
            with (folder / "metrics.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            events = [json.loads(l) for l in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()]
            assert len(rows) == 1 and rows[0]["episode_id"] == episode
            assert sum(e["event"] == "episode_end" for e in events) == 1
            return folder
        if folder.exists():
            log = (folder / "process.log").read_text(encoding="utf-8") if (folder / "process.log").exists() else ""
            if "LLM request failed" not in log:
                raise RuntimeError(f"Partial non-transport attempt requires audit: {folder}")
            continue
        folder.mkdir(parents=True)
        flags = ["--scenario-file", str(out / job["scenario_file"]), "--condition", job["condition"], "--seed", str(job["seed"]), "--out", str(folder)]
        cmd = [sys.executable, "-m", "c06.robustness", *flags]
        if mock:
            cmd.append("--mock")
        elif not job["condition"].startswith("R"):
            cmd = [sys.executable, str(ROOT / "tools/run_with_api.py"), "--module", "c06.robustness",
                   "--model", "deepseek-v4.1-flash-1017", "--thinking", "disabled", "--max-tokens", "3000", *flags]
        print(f"starting {episode} attempt {attempt}", flush=True)
        with (folder / "process.log").open("w", encoding="utf-8") as f:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            print(f"completed {episode}", flush=True)
            return folder
        if "LLM request failed" not in (folder / "process.log").read_text(encoding="utf-8"):
            raise RuntimeError(f"Non-transport failure: {folder}")
        print(f"transport failure retained {episode}", flush=True)
    raise RuntimeError(f"Transport attempts exhausted: {episode}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="robustness_deepseek_n5")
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
        assert json.loads(path.read_text(encoding="utf-8")) == plan, "Frozen plan changed; use a new directory"
    else:
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Frozen plan: {len(plan['jobs'])} episodes", flush=True)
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
                assert hashlib.sha256(target.read_bytes()).hexdigest() == digest, name
            else:
                shutil.copy2(ROOT / name, target)
        with ThreadPoolExecutor(max_workers=2) as pool:
            sources = list(pool.map(partial(run_one, out=out, mock=a.mock), plan["jobs"]))
        if (out / "metrics.csv").exists() or (out / "log.jsonl").exists():
            raise RuntimeError("Merged output exists; do not overwrite")
        subprocess.run([sys.executable, str(ROOT / "tools/merge_runs.py"), str(out), *(str(s) for s in sources)], check=True)
        (out / "manifest.json").write_text(json.dumps(dict(plan, source_snapshot="source_snapshot",
            sources=[s.relative_to(ROOT).as_posix() for s in sources]), ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
