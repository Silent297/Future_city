"""Freeze and execute the two user-authorized mechanism experiments."""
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
sys.path.insert(0, str(ROOT / "src"))
from c06.mechanism import CONDITIONS, EXPERIMENTS


def make_plan(repeats=5, seed_start=6, mock=False):
    jobs = [{"scenario": s, "condition": c, "seed": seed}
            for s in ("S1", "S2", "S3") for c in CONDITIONS
            for seed in range(seed_start, seed_start + repeats)]
    random.Random(2026112702).shuffle(jobs)
    files = list((ROOT / "src/c06").glob("*.py")) + list((ROOT / "scenarios").glob("*.json"))
    files += [ROOT / "tools" / n for n in ("run_mechanisms.py", "run_with_api.py", "merge_runs.py")]
    return {"version": "mechanism-v1", "experiments": EXPERIMENTS,
            "conditions": CONDITIONS, "jobs": jobs, "repeats": repeats, "seed_start": seed_start,
            "model": "mock" if mock else "deepseek-v4.1-flash-1017", "mock": mock,
            "thinking": "disabled", "temperature": 0, "max_tokens": 3000,
            "concurrency": 2, "decision_failure": "empty", "order_seed": 2026112702,
            "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}}


def run_one(job, parts, mock):
    episode = f"{job['scenario']}-{job['condition']}-{job['seed']}"
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    for attempt in (1, 2):
        folder = parts / episode / f"attempt_{attempt}"
        if (folder / "metrics.csv").exists():
            with (folder / "metrics.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            events = [json.loads(l) for l in (folder / "log.jsonl").read_text(encoding="utf-8").splitlines()]
            if len(rows) != 1 or rows[0]["episode_id"] != episode or sum(e["event"] == "episode_end" for e in events) != 1:
                raise RuntimeError(f"Incomplete result marker: {folder}")
            return folder
        if folder.exists():
            # Only an explicitly documented transport failure can be retried.
            log = (folder / "process.log").read_text(encoding="utf-8") if (folder / "process.log").exists() else ""
            if "LLM request failed" not in log:
                raise RuntimeError(f"Partial non-transport attempt requires audit: {folder}")
            continue
        folder.mkdir(parents=True)
        flags = ["--scenario", job["scenario"], "--condition", job["condition"], "--seed", str(job["seed"]), "--out", str(folder)]
        cmd = [sys.executable, "-m", "c06.mechanism", *flags]
        if mock:
            cmd.append("--mock")
        elif job["condition"] != "RR":
            cmd = [sys.executable, str(ROOT / "tools/run_with_api.py"), "--module", "c06.mechanism",
                   "--model", "deepseek-v4.1-flash-1017", "--thinking", "disabled", "--max-tokens", "3000", *flags]
        print(f"starting {episode} attempt {attempt}", flush=True)
        with (folder / "process.log").open("w", encoding="utf-8") as f:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            print(f"completed {episode}", flush=True)
            return folder
        if "LLM request failed" not in (folder / "process.log").read_text(encoding="utf-8"):
            raise RuntimeError(f"Non-transport error: {folder}")
        print(f"transport failure retained: {episode}", flush=True)
    raise RuntimeError(f"Transport attempts exhausted: {episode}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="mechanisms_deepseek_n5")
    p.add_argument("--repeats", type=int, choices=[1, 5], default=5)
    p.add_argument("--seed-start", type=int, default=6)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        p.error("invalid run-id")
    if not args.mock and (args.repeats != 5 or args.seed_start != 6):
        p.error("Formal experiments use the fixed five repeats, seeds 6..10")
    out = ROOT / "runs" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    plan = make_plan(args.repeats, args.seed_start, args.mock)
    # JSON roundtrip normalizes tuples in CONDITIONS.
    plan = json.loads(json.dumps(plan))
    path = out / "plan.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise RuntimeError("Frozen plan differs; use a new directory")
    else:
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Fixed plan: {len(plan['jobs'])} episodes, two experiments sharing I1F/I1M", flush=True)
    if not args.execute:
        print("No API requests sent.")
        return
    if (out / "manifest.json").exists():
        print("Complete manifest already exists; analyze without rerunning.")
        return
    lock = out / "run.lock"
    with lock.open("x", encoding="utf-8") as f:
        json.dump({"pid": os.getpid(), "owner": "codex", "run_id": args.run_id}, f)
    try:
        for name, digest in plan["source_sha256"].items():
            target = out / "source_snapshot" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                assert hashlib.sha256(target.read_bytes()).hexdigest() == digest, name
            else:
                shutil.copy2(ROOT / name, target)
        with ThreadPoolExecutor(max_workers=2) as pool:
            sources = list(pool.map(partial(run_one, parts=out / "parts", mock=args.mock), plan["jobs"]))
        if (out / "metrics.csv").exists() or (out / "log.jsonl").exists():
            raise RuntimeError("Merged outputs already exist; audit before merging")
        subprocess.run([sys.executable, str(ROOT / "tools/merge_runs.py"), str(out), *(str(s) for s in sources)], check=True)
        manifest = dict(plan, source_snapshot="source_snapshot", sources=[s.relative_to(ROOT).as_posix() for s in sources])
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
