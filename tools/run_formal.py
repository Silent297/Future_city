"""Prepare a fixed experiment plan; execute only when explicitly requested."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def build_plan(repeats, mock):
    jobs = [{"scenario": s, "condition": c, "seed": seed}
            for s in ("S1", "S2", "S3")
            for c in ("R", "S", "M2", "M3")
            for seed in range(1, repeats + 1)]
    random.Random(20261127).shuffle(jobs)
    return {
        "plan_version": 1, "protocol_version": "v2", "decision_failure": "empty",
        "model": "mock" if mock else "deepseek-v4.1-flash-1017",
        "thinking": "disabled", "temperature": 0, "max_tokens": 3000,
        "concurrency": 2, "order_seed": 20261127, "repeats": repeats,
        "mock": mock, "jobs": jobs,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted((ROOT / "src/c06").glob("*.py"))},
    }


def run_one(job, parts, mock):
    episode = f"{job['scenario']}-{job['condition']}-{job['seed']}"
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT/"src"), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    for attempt in range(1, 3):
        folder = parts / episode / f"attempt_{attempt}"
        if (folder/"metrics.csv").exists():
            with (folder/"metrics.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) == 1 and rows[0]["episode_id"] == episode:
                return folder
        if folder.exists():
            continue
        folder.mkdir(parents=True)
        flags = ["--protocol-version", "v2", "--decision-failure", "empty",
                 "--scenario", job["scenario"], "--condition", job["condition"],
                 "--seed", str(job["seed"]), "--out", str(folder)]
        command = [sys.executable, "-m", "c06.run", "--mock-llm", *flags]
        if not mock:
            command = [sys.executable, str(ROOT/"tools/run_with_api.py"),
                       "--model", "deepseek-v4.1-flash-1017", "--thinking", "disabled",
                       "--max-tokens", "3000", *flags]
        print(f"starting {episode} attempt {attempt}", flush=True)
        with (folder/"process.log").open("w", encoding="utf-8") as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            print(f"completed {episode}", flush=True)
            return folder
        error = (folder/"process.log").read_text(encoding="utf-8")
        if "LLM request failed" not in error:
            raise RuntimeError(f"{episode}: non-transport error, inspect {folder/'process.log'}")
        print(f"transport failure {episode}; attempt retained", flush=True)
    raise RuntimeError(f"{episode}: no complete transport attempt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, choices=[3, 5], default=5)
    parser.add_argument("--run-id")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    run_id = args.run_id or f"formal_deepseek_fresh_n{args.repeats}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        parser.error("invalid run-id")
    out = ROOT/"runs"/run_id
    out.mkdir(parents=True, exist_ok=True)
    plan = build_plan(args.repeats, args.mock)
    path = out/"plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise RuntimeError("Existing plan differs. Use a new run-id for changed code or settings.")
    else:
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Plan {path}: {len(plan['jobs'])} episodes, {9*args.repeats} model episodes", flush=True)
    if not args.execute:
        print("Plan prepared; no model requests sent.")
        return
    for name, digest in plan["source_sha256"].items():
        source = ROOT/name
        target = out/"source_snapshot"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Snapshot mismatch: {name}")
        else:
            shutil.copy2(source, target)
    parts = out/"parts"
    with ThreadPoolExecutor(max_workers=plan["concurrency"]) as pool:
        sources = list(pool.map(partial(run_one, parts=parts, mock=args.mock), plan["jobs"]))
    if (out/"metrics.csv").exists() or (out/"log.jsonl").exists():
        raise RuntimeError("Merged output already exists. Analyze it without overwriting.")
    subprocess.run([sys.executable, str(ROOT/"tools/merge_runs.py"), str(out),
                    *(str(p) for p in sources)], check=True)
    (out/"manifest.json").write_text(json.dumps({
        **plan, "source_snapshot": "source_snapshot",
        "sources": [str(p.relative_to(ROOT)) for p in sources],
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
