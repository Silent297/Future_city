"""Replay the post-hoc candidate repair with canonical budgets and frozen sources."""
from pathlib import Path
import hashlib
import json
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diagnose_road_candidates import repaired_proposals
from c06.closedloop import candidate_search
from c06.mechanism import fixed_selection, labeled_catalog
from c06.recovery import execute, inject, make_sim, warmup, warmup_digest
from c06.types import Role


def main():
    source=ROOT/'runs/recovery_deepseek_n5';run=ROOT/'runs/road_candidate_repair_v1'
    plan=json.loads((run/'plan.json').read_text());primary=json.loads((source/'plan.json').read_text(encoding='utf-8'))
    assert hashlib.sha256((ROOT/'tools/diagnose_road_candidates.py').read_bytes()).hexdigest()==plan['source_script_sha256']
    assert hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest()==plan['source_manifest_sha256']
    assert hashlib.sha256((source/'analysis/episode_detail.csv').read_bytes()).hexdigest()==plan['source_analysis_sha256']
    for name,h in primary['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    data=pd.read_csv(run/'episode_detail.csv');verified=0;warmups={};hashes={}
    for job in plan['jobs']:
        path=run/f"{job['incident']}-{job['condition']}-{job['seed']}.jsonl"
        hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        es=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
        asset=source/f"variants/recovery-{job['seed']}.json"
        sim=make_sim(json.loads(asset.read_text(encoding='utf-8')),job['seed']);warmup(sim)
        assert es[0]==dict(event='warmup',warmup_sha256=warmup_digest(sim),state_after=sim.snapshot())
        if job['seed'] in warmups:assert warmups[job['seed']]==warmup_digest(sim)
        warmups[job['seed']]=warmup_digest(sim);verified+=3
        for rnd in range(2,9):
            sim.begin_round(rnd);incident=inject(sim,job['incident']) if rnd==2 else None
            catalog=labeled_catalog(sim);canonical={a.proposal_id:a.to_dict() for a in catalog}
            proposals,changed=repaired_proposals(sim,catalog)
            assert all(a.to_dict()==canonical[a.proposal_id] for a in proposals)
            assert all(sum(a.agent==role.value for a in proposals)<=2 for role in Role)
            if job['condition']=='RS':selected,_=candidate_search(sim,proposals,job['seed'])
            else:selected,_=fixed_selection(sim,proposals)
            assert len(selected)<=4 and all(a.to_dict() in [p.to_dict() for p in proposals] for a in selected)
            execute(sim,selected);sim.end_round();verified+=len(selected)
            assert es[rnd-1]==dict(event='round_end',round=rnd,incident=incident,candidate_rule_activated=changed,
                                  proposals=[a.to_dict() for a in proposals],selected=[a.to_dict() for a in selected],state_after=sim.snapshot())
        row=data[(data.condition==job['condition'])&(data.seed==job['seed'])&(data.incident==job['incident'])].iloc[0]
        assert row.loss==sim.metrics()['loss'] and row.final_trapped==sum(sim.state.trapped.values())
        assert row.access_M_D==sim.reachable('M','D')
    rs=pd.read_csv(run/'round_metrics.csv');pairs=pd.read_csv(run/'recovery_pairs.csv')
    never=[]
    for _,r in pairs.iterrows():
        none=rs[(rs.condition==r.condition)&(rs.seed==r.seed)&(rs.incident=='none')].set_index('round')
        road=rs[(rs.condition==r.condition)&(rs.seed==r.seed)&(rs.incident=='road')].set_index('round')
        never.append(all(road.loc[t].trapped<=none.loc[t].trapped and road.loc[t].critical_down<=none.loc[t].critical_down for t in range(2,9)))
    pairs['never_worse_than_none']=never;pairs.to_csv(run/'recovery_pairs.csv',index=False)
    check=json.loads((run/'verification.json').read_text())
    check.update(replay_ok=True,canonical_actions_checked=verified,warmup_equality_verified=True,log_sha256=hashes,
                 audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (run/'verification.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in check.items() if k!='log_sha256'},indent=2))


if __name__=='__main__':main()
