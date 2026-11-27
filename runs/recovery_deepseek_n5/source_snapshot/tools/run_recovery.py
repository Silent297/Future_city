"""Freeze and run 80 response trajectories with in-process merging on Windows."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from contextlib import redirect_stdout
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from c06.recovery import CONDITIONS, INCIDENTS, preflight, scenario_data
from run_closedloop import write_asset


def prepare(out,mock):
    seeds=[0] if mock else list(range(21,26))
    base=json.loads((ROOT/'scenarios/s3.json').read_text(encoding='utf-8'))
    assets={}; jobs=[]; checks=[]
    for seed in seeds:
        data=scenario_data(base,seed); checks.append(preflight(data,seed))
        name=f'variants/recovery-{seed}.json'; write_asset(out,name,data,assets)
        for condition in CONDITIONS:
            for incident in INCIDENTS:
                jobs.append(dict(id=f'recovery-{incident}-{condition}-{seed}',condition=condition,incident=incident,
                                 seed=seed,scenario='S3',scenario_file=name))
    write_asset(out,'preflight.json',checks,assets)
    random.Random(2026112706).shuffle(jobs)
    for job in jobs: write_asset(out,f"jobs/{job['id']}.json",job,assets)
    paths=list((ROOT/'src/c06').glob('*.py'))
    paths += [ROOT/'tools'/n for n in ['run_recovery.py','run_recovery_with_api.py','run_with_api.py','run_closedloop.py','merge_runs.py']]
    return dict(version='recovery-v1',jobs=jobs,seeds=seeds,repeats=len(seeds),mock=mock,model='mock' if mock else 'deepseek-v4.1-flash-1017',
                thinking='disabled',temperature=0,max_tokens=3000,concurrency=2,rounds=8,controlled_rounds=list(range(2,9)),
                base_model_calls=2*len(INCIDENTS)*len(seeds)*7*4,incident_round=2,shared_scripted_warmup=True,
                decision_failure='empty',candidate_cap_per_role=2,final_action_cap=4,
                source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
                assets_sha256=assets)


def completed(out,job):
    for folder in sorted((out/'parts'/job['id']).glob('attempt_*')):
        if not (folder/'complete.json').exists(): continue
        marker=json.loads((folder/'complete.json').read_text())
        assert marker['episode_id']==job['id'] and marker['log_sha256']==hashlib.sha256((folder/'log.jsonl').read_bytes()).hexdigest()
        with (folder/'metrics.csv').open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
        assert len(rows)==1 and rows[0]['episode_id']==job['id']
        return folder


def run_one(job,out,mock):
    done=completed(out,job)
    if done:return done
    env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    for attempt in [1,2]:
        folder=out/'parts'/job['id']/f'attempt_{attempt}'
        if folder.exists():
            log=(folder/'process.log').read_text(encoding='utf-8') if (folder/'process.log').exists() else ''
            if 'LLM request failed' not in log:raise RuntimeError(f'Partial non-transport attempt requires audit: {folder}')
            continue
        folder.mkdir(parents=True)
        flags=['--job-file',str(out/f"jobs/{job['id']}.json"),'--scenario-file',str(out/job['scenario_file']),'--out',str(folder)]
        cmd=[sys.executable,'-m','c06.recovery',*flags]
        if mock:cmd.append('--mock')
        elif job['condition'] in ['MF','MS']:cmd=[sys.executable,str(ROOT/'tools/run_recovery_with_api.py'),*flags]
        print(f"starting {job['id']} attempt {attempt}",flush=True)
        with (folder/'process.log').open('w',encoding='utf-8') as f:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode==0:
            assert completed(out,job)==folder; print(f"completed {job['id']}",flush=True);return folder
        if 'LLM request failed' not in (folder/'process.log').read_text(encoding='utf-8'):
            raise RuntimeError(f'Non-transport failure: {folder}')
        print(f"transport failure retained {job['id']}",flush=True)
    raise RuntimeError(f"Transport attempts exhausted: {job['id']}")


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-id',default='recovery_deepseek_n5');p.add_argument('--mock',action='store_true');p.add_argument('--execute',action='store_true')
    a=p.parse_args();assert a.run_id.replace('_','').replace('-','').isalnum()
    out=ROOT/'runs'/a.run_id;out.mkdir(parents=True,exist_ok=True)
    plan=prepare(out,a.mock);path=out/'plan.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==plan,'Frozen plan changed'
    else:path.write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f"Frozen plan: {len(plan['jobs'])} complete eight-round trajectories; physical gates all passed",flush=True)
    if not a.execute:print('No API requests sent.');return
    if (out/'manifest.json').exists():print('Completed manifest exists; no rerun.');return
    lock=out/'run.lock'
    with lock.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),owner='codex'),f)
    try:
        for name,digest in plan['source_sha256'].items():
            dest=out/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest
            else:shutil.copy2(ROOT/name,dest)
        with ThreadPoolExecutor(max_workers=2) as pool:sources=list(pool.map(partial(run_one,out=out,mock=a.mock),plan['jobs']))
        assert not (out/'metrics.csv').exists() and not (out/'log.jsonl').exists(),'Merged output is preserved'
        import merge_runs
        original=sys.argv
        try:
            sys.argv=['merge_runs.py',str(out),*map(str,sources)]
            with (out/'merge_process.log').open('w',encoding='utf-8') as f,redirect_stdout(f):merge_runs.main()
        finally:sys.argv=original
        manifest=dict(plan,source_snapshot='source_snapshot',sources=[s.relative_to(ROOT).as_posix() for s in sources])
        (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        print(f'Merged {len(sources)} trajectories in-process.',flush=True)
    finally:lock.unlink()


if __name__=='__main__':main()
