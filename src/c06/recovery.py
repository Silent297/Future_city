"""Independent eight-round response benchmark with equal physical exposure."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from .actions import ORDER_INDEX
from .agents import ACTION_MENU
from .closedloop import CONTROLLERS, candidate_search, decision_world
from .decision import select_proposal_ids, validate_plan
from .llm import OpenAICompatibleClient
from .mechanism import OfflineClient, catalog_entries, fixed_selection, labeled_catalog, rule_proposals
from .revised import ModelDecision
from .robustness import generate_variant, safe_selection
from .runner import EpisodeLogger, append_metrics, metric_row
from .scenarios import parse_scenario
from .simulator import Simulator
from .types import Action, Event, Role

CONDITIONS=['RF','RS','MF','MS']
INCIDENTS=['none','road','pump','demand']
SYSTEM_SUFFIX=('从本部门catalog选至多2个id，返回JSON selected_ids数组，允许空数组。'
               '目录为空则返回空数组。关注资源、剩余轮次和已发生事件。\n'+ACTION_MENU)


def scenario_data(base,seed):
    data=copy.deepcopy(base)
    data['resources']['rescue_teams']=8
    data['events']=[dict(round=i,rain=rain,trapped_new={'D':60} if i==1 else {},notes='controlled recovery weather')
                    for i,rain in enumerate([10,26,18,4,0],1)]
    data=generate_variant(data,seed)
    data['rounds']=8
    data['events'] += [dict(round=i,rain=0,trapped_new={},notes='controlled dry recovery window') for i in [6,7,8]]
    data['name']=f'controlled eight-round recovery seed {seed}'
    data['designed_conflicts']=[dict(round=2,type='reachability',agents=['交通','应急'],description='Potential depot-access outage and emergency response'),
                               dict(round=2,type='resource',agents=['交通','应急'],description='Potential pump replacement and rescue resource allocation')]
    make_sim(data,seed)
    return data


def make_sim(data,seed):
    assert data['rounds']==8
    assert [e['round'] for e in data['events']]==list(range(1,9))
    base=copy.deepcopy(data); base['rounds']=5; base['events']=base['events'][:5]
    scenario=parse_scenario(base)
    scenario.rounds=8
    scenario.events=[Event.from_dict(e) for e in data['events']]
    return Simulator(scenario,seed)


def execute(sim,actions):
    assert not validate_plan(sim,actions)
    results=[]
    for action in sorted(actions,key=lambda a:ORDER_INDEX.get(a.action,99)):
        result=sim.execute_action(action); assert result.ok,result.detail
        results.append(result)
    return results


def warmup(sim):
    sim.begin_round(1)
    actions=[Action(Role.METEOROLOGY.value,'issue_alert',amount=1,proposal_id='warmup-alert'),
             Action(Role.EMERGENCY.value,'deploy_pump',target='D',amount=1,proposal_id='warmup-pump'),
             Action(Role.EMERGENCY.value,'open_shelter',target='S1',amount=1,proposal_id='warmup-shelter')]
    execute(sim,actions); sim.end_round()
    return actions


def warmup_digest(sim):
    # snapshot alone omits deployments; include them explicitly for the shared start.
    payload=dict(state=sim.snapshot(),deployments=[dict(target=p.target,rounds_left=p.rounds_left) for p in sim.state.pump_deployments])
    return hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def inject(sim,kind):
    if kind=='none': return dict(kind=kind,realized_units=0)
    if kind=='road':
        edges=['R21','R22']; flags=sim.road_passable()
        assert all(flags[e] for e in edges),'Road exposure is not positive'
        assert sim.reachable('M','D')
        for edge in edges: sim.state.road_closed[edge]=True
        assert not sim.reachable('M','D')
        return dict(kind=kind,edges=edges,realized_units=2,access_before=True,access_after=False)
    if kind=='pump':
        deployments=[p for p in sim.state.pump_deployments if p.target=='D' and p.rounds_left==1]
        assert len(deployments)==1,'Expected exactly one in-service warmup pump'
        sim.state.pump_deployments.remove(deployments[0])
        return dict(kind=kind,target='D',realized_units=1,lost_active_pumps=1,remaining_effective_rounds=1,
                    free_pumps_unchanged=sim.state.resources.pumps)
    if kind=='demand':
        before=sim.state.trapped['D']; sim.state.trapped['D']+=90; sim.trapped_generated+=90
        return dict(kind=kind,target='D',realized_units=90,trapped_before=before,trapped_after=sim.state.trapped['D'])
    raise ValueError(kind)


def preflight(data,seed):
    sim=make_sim(data,seed); warmup(sim); digest=warmup_digest(sim); sim.begin_round(2)
    physical={}; controls={}
    for kind in INCIDENTS:
        trial=copy.deepcopy(sim); incident=inject(trial,kind); physical[kind]=incident
        for policy in ['no_action','safe']:
            branch=copy.deepcopy(trial); states=[]
            for rnd in range(2,9):
                if rnd>2: branch.begin_round(rnd)
                if policy=='safe': execute(branch,safe_selection(branch))
                branch.end_round()
                states.append(dict(round=rnd,depth_D=branch.state.depth['D'],trapped=sum(branch.state.trapped.values()),
                                   access_M_D=branch.reachable('M','D')))
            controls[kind+':'+policy]=states
    assert physical['road']['realized_units']==2 and physical['pump']['realized_units']==1 and physical['demand']['realized_units']==90
    baseline=controls['none:no_action']; pump=controls['pump:no_action']
    assert all(x['access_M_D'] for x in baseline),'Control access is naturally blocked'
    assert pump[1]['depth_D'] > baseline[1]['depth_D']+1e-6,'Pump outage has no drainage consequence'
    return dict(seed=seed,warmup_sha256=digest,physical=physical,controls=controls,
                pump_next_round_extra_depth=pump[1]['depth_D']-baseline[1]['depth_D'],gates_passed=True)


def propose(sim,condition,seed,model,logger,incident):
    catalog=labeled_catalog(sim)
    world=decision_world(sim,seed)
    logger.log('observation',sim.state.round,'audit',dict(world=world,catalog=catalog_entries(catalog)))
    proposals=[]
    if CONTROLLERS[condition][0]=='rule':
        proposals=rule_proposals(sim,catalog)
        for role in Role: logger.log('proposal',sim.state.round,role.value,dict(proposals=[a.to_dict() for a in proposals if a.agent==role.value]))
    else:
        for role in Role:
            candidates=[a for a in catalog if a.agent==role.value]
            actions=model.ask(sim,role.value,
                f'你是{role.value}部门参谋。与其他部门共享当前态势，优先生命安全与设施恢复。'+SYSTEM_SUFFIX,
                dict(world=world,catalog=catalog_entries(candidates),incident=incident),
                lambda data,candidates=candidates:select_proposal_ids(data,candidates,2))
            proposals.extend(actions)
            logger.log('proposal',sim.state.round,role.value,dict(proposals=[a.to_dict() for a in actions]))
    if CONTROLLERS[condition][1]=='search': selected,diagnostics=candidate_search(sim,proposals,seed)
    else:
        selected,skipped=fixed_selection(sim,proposals); diagnostics=dict(fixed_skipped=skipped)
    return proposals,selected,diagnostics


def run_episode(job,data,out,client,mock=False):
    sim=make_sim(data,job['seed']); logger=EpisodeLogger(out/'log.jsonl',job['id'],job['condition'],'S3',job['seed'],False)
    model=ModelDecision(client,logger,'empty'); started=time.perf_counter()
    try:
        logger.log('episode_start',payload=dict(protocol='recovery-v1',job=job,scenario_data=data,mock=mock,decision_failure_policy='empty'))
        actions=warmup(sim)
        logger.log('warmup',1,'script',dict(actions=[a.to_dict() for a in actions],state_after=sim.snapshot(),warmup_sha256=warmup_digest(sim)))
        for rnd in range(2,9):
            sim.begin_round(rnd)
            incident=inject(sim,job['incident']) if rnd==2 else None
            if incident is not None: logger.log('incident',rnd,'system',incident)
            visible=incident if incident and incident['kind']!='none' else None
            proposals,selected,diagnostics=propose(sim,job['condition'],job['seed'],model,logger,visible)
            logger.log('resolution',rnd,'finalizer',dict(proposals=[a.to_dict() for a in proposals],selected=[a.to_dict() for a in selected],diagnostics=diagnostics,fallback=False))
            for result in execute(sim,selected):
                logger.log('action',rnd,result.action.agent,dict(action=result.action.to_dict(),ok=result.ok,detail=result.detail,effect=result.effect))
            bookkeeping=sim.end_round()
            logger.log('round_end',rnd,'system',dict(state_after=sim.snapshot(),bookkeeping=bookkeeping,metrics=sim.metrics(),
                        access_M_D=sim.reachable('M','D'),pump_deployments=[dict(target=p.target,rounds_left=p.rounds_left) for p in sim.state.pump_deployments]))
        logger.log('episode_end',payload=dict(calls=model.calls,corrections=model.corrections,failures=model.failures,
                   wall_seconds=time.perf_counter()-started,charged_tokens=model.tokens_in+model.tokens_out,metrics=sim.metrics()),
                   tokens_in=model.tokens_in,tokens_out=model.tokens_out,latency_ms=model.latency_ms,model=client.model if client else 'rule')
        return metric_row(job['id'],job['condition'],'S3',job['seed'],sim,0,0,0,model.tokens_in,model.tokens_out,model.latency_ms)
    finally: logger.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--job-file',type=Path,required=True); p.add_argument('--scenario-file',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True); p.add_argument('--mock',action='store_true'); a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    assert not (a.out/'log.jsonl').exists(),'Existing episode is preserved'
    job=json.loads(a.job_file.read_text(encoding='utf-8')); data=json.loads(a.scenario_file.read_text(encoding='utf-8'))
    client=OfflineClient() if a.mock else (OpenAICompatibleClient.from_env() if job['condition'] in ['MF','MS'] else None)
    row=run_episode(job,data,a.out,client,a.mock); append_metrics(a.out/'metrics.csv',[row],fresh=True)
    (a.out/'complete.json').write_text(json.dumps(dict(episode_id=job['id'],log_sha256=hashlib.sha256((a.out/'log.jsonl').read_bytes()).hexdigest())),encoding='utf-8')


if __name__=='__main__': main()
