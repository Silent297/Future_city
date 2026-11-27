"""Replay all recovery messages/actions, verify positive exposure and analyze pairs."""
from collections import Counter
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import shutil
import sys

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from c06.agents import ACTION_MENU
from c06.closedloop import CONTROLLERS, candidate_search, decision_world
from c06.decision import select_proposal_ids, validate_plan
from c06.agents import _load_json_object
from c06.mechanism import catalog_entries, fixed_selection, labeled_catalog, rule_proposals
from c06.recovery import CONDITIONS, INCIDENTS, SYSTEM_SUFFIX, execute, inject, make_sim, preflight, warmup, warmup_digest
from c06.runner import metric_row
from c06.types import Action, Role
from c06.analysis import bootstrap_ci


def audit(job,events,data,plan):
    start=events[0]['payload']
    assert events[0]['event']=='episode_start' and start['job']==job and start['scenario_data']==data
    assert start['protocol']=='recovery-v1' and start['mock']==plan['mock'] and start['decision_failure_policy']=='empty'
    sim=make_sim(data,job['seed']);expected=warmup(sim)
    record=next(e['payload'] for e in events if e['event']=='warmup')
    assert record==dict(actions=[a.to_dict() for a in expected],state_after=sim.snapshot(),warmup_sha256=warmup_digest(sim))
    digest=record['warmup_sha256'];actions=[];rounds=[];flows=[];calls_all=[];failures=[];verified=3

    def round_row(rnd,bookkeeping=None,incident=None):
        return dict(episode_id=job['id'],condition=job['condition'],seed=job['seed'],incident=job['incident'],round=rnd,
                    trapped=sum(sim.state.trapped.values()),moved=sum(sim.state.evacuated.values()),
                    critical_down=bookkeeping['critical_down'] if bookkeeping else 0,
                    depth_D=sim.state.depth['D'],access_M_D=sim.reachable('M','D'),
                    pumps=sim.state.resources.pumps,rescue_teams=sim.state.resources.rescue_teams,
                    active_pumps=len(sim.state.pump_deployments),loss=sim.metrics()['loss'],
                    realized_units=incident['realized_units'] if incident else 0)
    rounds.append(round_row(1))
    realized=0
    for rnd in range(2,9):
        sim.begin_round(rnd);subset=[e for e in events if e['round']==rnd]
        incident=inject(sim,job['incident']) if rnd==2 else None
        if incident is not None:
            assert next(e['payload'] for e in subset if e['event']=='incident')==incident
            realized=incident['realized_units']
        world=decision_world(sim,job['seed']);catalog=labeled_catalog(sim);canonical={a.proposal_id:a.to_dict() for a in catalog}
        assert next(e['payload'] for e in subset if e['event']=='observation')==dict(world=world,catalog=catalog_entries(catalog))
        record=next(e['payload'] for e in subset if e['event']=='resolution' and e['agent']=='finalizer')
        proposals=[Action.from_dict(a) for a in record['proposals']];selected=[Action.from_dict(a) for a in record['selected']]
        assert not record['fallback'] and len(proposals)<=8 and len(selected)<=4
        assert len({a.proposal_id for a in proposals})==len(proposals)
        assert all(a.to_dict()==canonical[a.proposal_id] for a in proposals)
        assert all(a.to_dict() in record['proposals'] for a in selected)
        props=[e for e in subset if e['event']=='proposal']
        assert [e['agent'] for e in props]==[r.value for r in Role]
        assert [a for e in props for a in e['payload']['proposals']]==record['proposals']
        calls=[e for e in subset if e['payload'].get('kind')=='model_call'];calls_all.extend(calls)
        is_model=job['condition'] in ['MF','MS']
        assert sum(e['payload']['attempt']==0 for e in calls)==(4 if is_model else 0)
        if not is_model:assert record['proposals']==[a.to_dict() for a in rule_proposals(sim,catalog)]
        for role in Role:
            own=[a for a in catalog if a.agent==role.value]
            logged=next(e['payload']['proposals'] for e in props if e['agent']==role.value)
            assert len(logged)<=2 and all(a['agent']==role.value for a in logged)
            if not is_model:continue
            role_calls=[e for e in calls if e['agent']==role.value]
            assert [e['payload']['attempt'] for e in role_calls] in [[0],[0,1]]
            parsed=None
            for i,e in enumerate(role_calls):
                msgs=e['payload']['messages']
                assert msgs[0]==dict(role='system',content=f'你是{role.value}部门参谋。与其他部门共享当前态势，优先生命安全与设施恢复。'+SYSTEM_SUFFIX)
                assert json.loads(msgs[1]['content'])==dict(world=world,catalog=catalog_entries(own),incident=incident if incident and incident['kind']!='none' else None)
                # JSONL sorts object keys; restore ModelDecision's role/content order before hashing.
                original_order=[dict(role=m['role'],content=m['content']) for m in msgs]
                assert e['prompt_hash']==hashlib.sha256(json.dumps(original_order,ensure_ascii=False).encode()).hexdigest()[:16]
                if not plan['mock']:assert e['model']==plan['model']
                try:
                    decoded=_load_json_object(e['payload']['raw'])
                    if not isinstance(decoded,dict):raise ValueError('response must be a JSON object')
                    parsed=select_proposal_ids(decoded,own,2)
                except (ValueError,TypeError,KeyError,json.JSONDecodeError):parsed=None
                if i<len(role_calls)-1:assert parsed is None,'Unnecessary correction'
            failed=[e for e in subset if e['agent']==role.value and e['payload'].get('kind')=='decision_failure']
            assert bool(failed)==(parsed is None)
            assert logged==([a.to_dict() for a in parsed] if parsed is not None else [])
            for e in failed:failures.append(dict(episode_id=job['id'],round=rnd,agent=role.value,**e['payload']))
        if CONTROLLERS[job['condition']][1]=='search':chosen,diagnostics=candidate_search(sim,proposals,job['seed'])
        else:
            chosen,skipped=fixed_selection(sim,proposals);diagnostics=dict(fixed_skipped=skipped)
        assert record['selected']==[a.to_dict() for a in chosen] and record['diagnostics']==diagnostics
        assert not validate_plan(sim,selected)
        results=execute(sim,selected);actual=[e['payload'] for e in subset if e['event']=='action']
        assert len(results)==len(actual)
        for result,entry in zip(results,actual):
            assert entry==dict(action=result.action.to_dict(),ok=result.ok,detail=result.detail,effect=result.effect)
            actions.append(dict(episode_id=job['id'],condition=job['condition'],seed=job['seed'],incident=job['incident'],round=rnd,**entry['action']))
        verified+=len(results)
        bookkeeping=sim.end_round();end=next(e['payload'] for e in subset if e['event']=='round_end')
        assert end==dict(state_after=sim.snapshot(),bookkeeping=bookkeeping,metrics=sim.metrics(),access_M_D=sim.reachable('M','D'),
                         pump_deployments=[dict(target=p.target,rounds_left=p.rounds_left) for p in sim.state.pump_deployments])
        rounds.append(round_row(rnd,bookkeeping,incident))
        for role in Role:
            flows.append(dict(episode_id=job['id'],condition=job['condition'],incident=job['incident'],round=rnd,role=role.value,
                              proposed=sum(a.agent==role.value for a in proposals),selected=sum(a.agent==role.value for a in selected)))
    end=next(e['payload'] for e in events if e['event']=='episode_end')
    usage=[sum(e[k] for e in calls_all) for k in ['tokens_in','tokens_out','latency_ms']]
    assert end['calls']==len(calls_all) and end['corrections']==sum(e['payload']['attempt']==1 for e in calls_all)
    assert end['failures']==len(failures) and end['charged_tokens']==sum(usage[:2]) and end['metrics']==sim.metrics()
    metric=metric_row(job['id'],job['condition'],'S3',job['seed'],sim,0,0,0,*usage)
    return dict(metric=metric,rounds=rounds,actions=actions,flows=flows,failures=failures,verified=verified,warmup_sha256=digest,
                detail=dict(episode_id=job['id'],incident=job['incident'],calls=len(calls_all),base_calls=sum(e['payload']['attempt']==0 for e in calls_all),
                            final_failures=len(failures),charged_tokens=sum(usage[:2]),wall_seconds=end['wall_seconds'],realized_units=realized))


def effect(name,values,**extra):
    mean,low,high=bootstrap_ci(values,n_boot=5000)
    return dict(effect=name,n=len(values),mean_delta=mean,ci_low=low,ci_high=high,negative_count=sum(v<0 for v in values),deltas=json.dumps(values),**extra)


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);a=p.parse_args();run=a.runs.resolve()
    plan=json.loads((run/'plan.json').read_text(encoding='utf-8'));manifest=json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    assert all(manifest[k]==v for k,v in plan.items())
    for name,h in plan['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
        assert hashlib.sha256((run/'source_snapshot'/name).read_bytes()).hexdigest()==h,name
    for name,h in plan['assets_sha256'].items():assert hashlib.sha256((run/name).read_bytes()).hexdigest()==h,name
    jobs={j['id']:j for j in plan['jobs']};results=[];warmups={};used=set()
    frame=pd.read_csv(run/'metrics.csv');assert len(frame)==len(jobs) and set(frame.episode_id)==set(jobs)
    for part in manifest['sources']:
        folder=ROOT/part;used.add(folder.resolve());raw=(folder/'log.jsonl').read_bytes()
        marker=json.loads((folder/'complete.json').read_text());assert marker['log_sha256']==hashlib.sha256(raw).hexdigest()
        es=[json.loads(l) for l in raw.decode('utf-8').splitlines()];job=jobs[marker['episode_id']]
        assert all(e['episode_id']==job['id'] for e in es)
        data=json.loads((run/job['scenario_file']).read_text(encoding='utf-8'))
        result=audit(job,es,data,plan);stored=frame[frame.episode_id==job['id']].iloc[0]
        for key,value in result['metric'].items():
            if key in ['episode_id','condition','scenario']:assert stored[key]==value
            else:assert abs(float(stored[key])-float(value))<1e-6,(job['id'],key)
        if job['seed'] in warmups:assert warmups[job['seed']]==result['warmup_sha256']
        warmups[job['seed']]=result['warmup_sha256'];results.append(result)
    assert len(results)==len(jobs)
    details=frame.merge(pd.DataFrame([r['detail'] for r in results]),on='episode_id',validate='one_to_one')
    rounds=pd.DataFrame([x for r in results for x in r['rounds']]);pairs=[]
    for c in CONDITIONS:
        for seed in plan['seeds']:
            baseline=details[(details.condition==c)&(details.seed==seed)&(details.incident=='none')].iloc[0]
            reference=rounds[rounds.episode_id==baseline.episode_id].set_index('round')
            for kind in INCIDENTS[1:]:
                case=details[(details.condition==c)&(details.seed==seed)&(details.incident==kind)].iloc[0]
                trajectory=rounds[rounds.episode_id==case.episode_id].set_index('round')
                at_or_below=lambda t:trajectory.loc[t].trapped<=reference.loc[t].trapped and trajectory.loc[t].critical_down<=reference.loc[t].critical_down
                stable=[r for r in range(2,9) if all(at_or_below(t) for t in range(r,9))]
                access=[r for r in range(2,9) if all(trajectory.loc[t].access_M_D for t in range(r,9))]
                pairs.append(dict(condition=c,seed=seed,incident=kind,episode_id=case.episode_id,none_id=baseline.episode_id,
                                  loss_delta=case.loss-baseline.loss,realized_units=case.realized_units,
                                  recovery_minutes=(stable[0]-1)*15 if stable else None,recovery_censored=not bool(stable),
                                  never_worse_than_none=all(at_or_below(t) for t in range(2,9)),
                                  access_restoration_minutes=(access[0]-1)*15 if access else None,
                                  excess_trapped_person_minutes=sum(trajectory.loc[r].trapped-reference.loc[r].trapped for r in range(2,9))*15,
                                  excess_depth_m_minutes=sum(trajectory.loc[r].depth_D-reference.loc[r].depth_D for r in range(2,9))*15))
    pairs=pd.DataFrame(pairs);effects=[];interactions=[]
    for (c,kind),g in pairs.groupby(['condition','incident']):
        assert set(g.realized_units)=={dict(road=2,pump=1,demand=90)[kind]}
        effects.append(effect(f'{kind}-none',g.loss_delta.tolist(),condition=c,incident=kind,recovered=int((~g.recovery_censored).sum()),
                              never_worse=int(g.never_worse_than_none.sum()),mean_excess_person_minutes=g.excess_trapped_person_minutes.mean()))
    for kind,g in pairs.groupby('incident'):
        pivot=g.pivot(index='seed',columns='condition',values='loss_delta').sort_index()
        for first,second in [('RF','MF'),('RS','MS'),('MF','MS'),('RF','RS')]:
            interactions.append(effect(second+'-'+first,(pivot[second]-pivot[first]).tolist(),incident=kind))
    abandoned=[]
    for folder in (run/'parts').glob('*/attempt_*'):
        if folder.resolve() in used:continue
        events=[json.loads(l) for l in (folder/'log.jsonl').read_text(encoding='utf-8').splitlines()] if (folder/'log.jsonl').exists() else []
        abandoned.append(dict(attempt=folder.relative_to(run).as_posix(),received_tokens=sum(e['tokens_in']+e['tokens_out'] for e in events if e['payload'].get('kind')=='model_call')))
    out=run/'analysis'
    if out.exists():
        backup=run/'_work/backup'/f'analysis.{datetime.now():%Y%m%d-%H%M%S%f}';backup.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(out,backup)
    out.mkdir(exist_ok=True)
    tables=dict(episode_detail=details,round_metrics=rounds,shock_pairs=pairs,shock_effects=pd.DataFrame(effects),response_interactions=pd.DataFrame(interactions),
                actions=pd.DataFrame([x for r in results for x in r['actions']]),flows=pd.DataFrame([x for r in results for x in r['flows']]),
                decision_failures=pd.DataFrame([x for r in results for x in r['failures']],columns=['episode_id','round','agent','kind','reason','policy','attempts']))
    for name,table in tables.items():table.to_csv(out/f'{name}.csv',index=False)
    checks=dict(complete_trajectories=len(details),rounds=8,controlled_rounds=7,replay_ok=True,warmup_equality_verified=True,
                positive_physical_exposures_verified=len(pairs),canonical_actions_checked=sum(r['verified'] for r in results),
                base_model_calls=int(details.base_calls.sum()),model_responses=int(details.calls.sum()),final_semantic_failures=int(details.final_failures.sum()),
                received_tokens_completed=int(details.charged_tokens.sum()),abandoned_attempts=abandoned,
                all_received_tokens=int(details.charged_tokens.sum())+sum(x['received_tokens'] for x in abandoned),mock=plan['mock'])
    assert checks['base_model_calls']==plan['base_model_calls']
    (out/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    shutil.copy2(Path(__file__),out/'analyze_recovery.py')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
