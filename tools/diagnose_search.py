"""Same-state, same-candidate simulator counterfactuals; no API or manuscript writes."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys
import time

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from c06.actions import ORDER_INDEX
from c06.agents import _forecast
from c06.closedloop import candidate_search
from c06.decision import validate_plan
from c06.mechanism import fixed_selection
from c06.robustness import projected_loss, safe_selection
from c06.scenarios import parse_scenario
from c06.simulator import Simulator
from c06.types import Action
from c06.analysis import bootstrap_ci


def execute(sim, actions):
    assert not validate_plan(sim,actions)
    for action in sorted(actions,key=lambda a:ORDER_INDEX.get(a.action,99)):
        assert sim.execute_action(action).ok


def actual_rollout(sim,actions,last_round):
    trial=copy.deepcopy(sim)
    before=trial.state.resources.to_dict()
    execute(trial,actions)
    after=trial.state.resources.to_dict()
    trial.end_round()
    for rnd in range(sim.state.round+1,last_round+1):
        trial.begin_round(rnd); execute(trial,safe_selection(trial)); trial.end_round()
    metrics=trial.metrics()
    return dict(loss=metrics['loss'],trapped=metrics['raw']['final_trapped'],
                outage_rounds=metrics['raw']['critical_outage_rounds'],
                resource_debits={k:before[k]-after[k] for k in before})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-id',default='search_diagnostic_v2');args=parser.parse_args()
    assert args.run_id.replace('_','').replace('-','').isalnum()
    source=ROOT/'runs/closedloop_deepseek_n5'
    out=ROOT/'runs'/args.run_id
    assert not (out/'verification.json').exists(),'Existing diagnostic is preserved'
    out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((source/'plan.json').read_text(encoding='utf-8'))
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    for name,digest in plan['source_sha256'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    jobs={j['id']:j for j in plan['jobs'] if j['experiment']=='core' and j['condition']!='FULL'}
    rows=[]; hashes={}; started=time.perf_counter()
    for folder in manifest['sources']:
        path=ROOT/folder/'log.jsonl'
        if path.parent.parent.name not in jobs: continue
        es=[json.loads(l) for l in path.read_text(encoding='utf-8').splitlines()]
        job=jobs[es[0]['episode_id']]
        hashes[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
        data=es[0]['payload']['scenario_data']
        sim=Simulator(parse_scenario(data),job['seed'])
        for rnd in range(1,6):
            sim.begin_round(rnd)
            decision=next(e['payload'] for e in es if e['round']==rnd and e['event']=='resolution' and e['agent']=='finalizer')
            proposals=[Action.from_dict(a) for a in decision['proposals']]
            fixed,_=fixed_selection(sim,proposals)
            searched,_=candidate_search(sim,proposals,job['seed'])
            scores={}
            for name,actions in [('fixed',fixed),('search',searched)]:
                scores[name]=dict(forecast=projected_loss(sim,actions,_forecast(sim.scenario,rnd,job['seed'])),
                                 actual_short=actual_rollout(sim,actions,min(5,rnd+2)),
                                 actual_final=actual_rollout(sim,actions,5))
            row=dict(episode_id=job['id'],scenario=job['scenario'],condition=job['condition'],seed=job['seed'],round=rnd,
                     candidates=len(proposals),fixed_actions=len(fixed),search_actions=len(searched),
                     fixed_amount=sum(a.amount for a in fixed),search_amount=sum(a.amount for a in searched),
                     same_plan={a.key() for a in fixed}=={a.key() for a in searched},
                     fixed_ids=json.dumps([a.proposal_id for a in fixed]),search_ids=json.dumps([a.proposal_id for a in searched]))
            for name,score in scores.items():
                row[name+'_forecast_loss']=score['forecast']
                for horizon in ['actual_short','actual_final']:
                    for metric in ['loss','trapped','outage_rounds']: row[f'{name}_{horizon}_{metric}']=score[horizon][metric]
                for key,value in score['actual_short']['resource_debits'].items(): row[f'{name}_debit_{key}']=value
            for metric in ['forecast_loss','actual_short_loss','actual_final_loss']:
                row['delta_'+metric]=row['search_'+metric]-row['fixed_'+metric]
            observed_final=next(e['payload']['metrics']['loss'] for e in es if e['event']=='episode_end')
            recorded_selector='search' if job['condition'] in ['RS','MS'] else 'fixed'
            selected=searched if recorded_selector=='search' else fixed
            assert {a.key() for a in selected}=={Action.from_dict(a).key() for a in decision['selected']}
            row['observed_endpoint_loss']=observed_final
            row['safe_continuation_endpoint_loss']=row[recorded_selector+'_actual_final_loss']
            row['observed_minus_safe_continuation']=observed_final-row['safe_continuation_endpoint_loss']
            row['forecast_short_reversal']=row['delta_forecast_loss'] < -1e-8 and row['delta_actual_short_loss'] > 1e-8
            row['forecast_final_reversal']=row['delta_forecast_loss'] < -1e-8 and row['delta_actual_final_loss'] > 1e-8
            rows.append(row)
            execute(sim,[Action.from_dict(a) for a in decision['selected']]); sim.end_round()
            expected=next(e['payload']['state_after'] for e in es if e['round']==rnd and e['event']=='round_end')
            assert sim.snapshot()==expected,(job['id'],rnd)
        print('audited',job['id'],flush=True)
    table=pd.DataFrame(rows)
    assert len(jobs)==60 and len(table)==300
    table.to_csv(out/'state_pairs.csv',index=False)
    trajectory=table.groupby(['episode_id','scenario','condition','seed'],as_index=False).agg(
        forecast_delta=('delta_forecast_loss','mean'),short_delta=('delta_actual_short_loss','mean'),
        final_delta=('delta_actual_final_loss','mean'),same_fraction=('same_plan','mean'),
        short_reversal_fraction=('forecast_short_reversal','mean'),final_reversal_fraction=('forecast_final_reversal','mean'),
        fixed_actions=('fixed_actions','sum'),search_actions=('search_actions','sum'),
        fixed_amount=('fixed_amount','sum'),search_amount=('search_amount','sum'),
        observed_minus_safe_continuation=('observed_minus_safe_continuation','mean'))
    trajectory.to_csv(out/'trajectory_summaries.csv',index=False)
    effects=[]
    for (family,condition),part in trajectory.groupby(['scenario','condition']):
        for metric in ['forecast_delta','short_delta','final_delta','observed_minus_safe_continuation']:
            values=part.sort_values('seed')[metric].tolist(); mean,low,high=bootstrap_ci(values,n_boot=5000)
            effects.append(dict(scenario=family,condition=condition,metric=metric,n=len(values),mean=mean,ci_low=low,ci_high=high,deltas=json.dumps(values)))
    pd.DataFrame(effects).to_csv(out/'effects.csv',index=False)
    receipt=dict(source='closedloop_deepseek_n5',episodes=60,states=300,actual_history_replay_ok=True,
                 simulator_counterfactual=True,new_model_calls=0,wall_seconds=time.perf_counter()-started,
                 source_log_sha256=hashes,execution_source_sha256=plan['source_sha256'],
                 diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'verification.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print('Verified 300 same-state comparisons; no API requests',flush=True)


if __name__=='__main__': main()
