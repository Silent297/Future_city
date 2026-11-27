"""Figures for same-state diagnostics and audited positive-exposure recovery."""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import os
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
CS=['RF','RS','MF','MS'];COLORS=dict(RF='#788490',RS='#238b73',MF='#cb883d',MS='#6652a3')


def packet(folder,mock=False):
    out=folder/'figures'
    if out.exists():
        backup=folder/'_work/backup'/f'figures.{datetime.now():%Y%m%d-%H%M%S%f}';backup.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(out,backup)
    out.mkdir(exist_ok=True);records={}
    def save(fig,name,caption,sources):
        if mock:fig.text(.5,.005,'OFFLINE MOCK — VALIDATION ONLY',ha='center',color='crimson')
        fig.tight_layout(rect=(0,.04,1,.98))
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=210,bbox_inches='tight')
        plt.close(fig);records[name]=dict(caption=caption,sources=sources)
    def finish():
        hashes={}
        for record in records.values():
            for name in record['sources']:
                p=folder/name;hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
        manifest=dict(mock=mock,figures=records,source_sha256=hashes,
                      plot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      outputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.suffix in ['.png','.pdf']})
        (out/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        lines=['# 补充实验图表与图注','']
        for name,record in records.items():lines += [f'## {name}','',record['caption'],'',f'![{name}]({name}.png)','']
        (out/'captions.md').write_text('\n'.join(lines),encoding='utf-8')
        shutil.copy2(Path(__file__),folder/'plot_supplement.py')
        print(f'Created {len(records)} figure sets: {out}',flush=True)
    return save,finish


def diagnostic(run):
    check=json.loads((run/'verification.json').read_text());assert check['actual_history_replay_ok'] and check['new_model_calls']==0
    states=pd.read_csv(run/'state_pairs.csv');effects=pd.read_csv(run/'effects.csv')
    save,finish=packet(run)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,family in zip(axes,['S1','S2','S3']):
        part=states[states.scenario==family]
        for c in CS:
            d=part[part.condition==c];ax.scatter(d.delta_forecast_loss,d.delta_actual_short_loss,color=COLORS[c],s=20,alpha=.6,label=c)
        low=min(part.delta_forecast_loss.min(),part.delta_actual_short_loss.min())-.005;high=max(part.delta_forecast_loss.max(),part.delta_actual_short_loss.max())+.005
        ax.plot([low,high],[low,high],color='#bbb',ls=':');ax.axvline(0,color='#aaa',lw=.8);ax.axhline(0,color='#aaa',lw=.8)
        ax.set_title(family+f' / reversals: {int(part.forecast_short_reversal.sum())}/{len(part)}')
        ax.set_xlabel('Search - fixed: forecast loss');ax.grid(alpha=.1)
    axes[0].set_ylabel('Search - fixed: scripted loss');axes[-1].legend(fontsize=8)
    save(fig,'D1_prediction_ranking','300个相同状态、相同候选的本地反事实。横轴为原雨量预测评分差，纵轴为相同长度真实脚本投影差；两者未来均用同一安全策略。每族独立刻度，点为状态而非独立样本。排序反转需预测差负而脚本差正；投影不是实际模型后续轨迹。',['state_pairs.csv','verification.json'])
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,family in zip(axes,['S1','S2','S3']):
        part=effects[(effects.scenario==family)&(effects.metric=='observed_minus_safe_continuation')].set_index('condition')
        for i,c in enumerate(CS):
            r=part.loc[c];ax.plot([r.ci_low,r.ci_high],[i,i],color=COLORS[c],lw=2);ax.scatter(r['mean'],i,color=COLORS[c])
        ax.axvline(0,color='#999',ls='--');ax.set_title(family);ax.set_xlabel('Observed endpoint - safe continuation')
    axes[0].set_yticks(range(4),CS);axes[0].invert_yaxis()
    save(fig,'D2_continuation_gap','固定当轮真实动作后，比较实际原轨迹局末损失与改用安全策略后续的仿真局末损失。先对每条轨迹的五个起点取均值，再在每族每来源条件的5种子上bootstrap。正值表示该替代后续更好；替代也改变未来候选来源与策略，不能单独归因于模型水平或作为在线收益。',['effects.csv','trajectory_summaries.csv'])
    fig,axes=plt.subplots(2,3,figsize=(13,6),sharey='row')
    for col,family in enumerate(['S1','S2','S3']):
        for row,(resource,label) in enumerate([('rescue_teams','Rescue task units / state'),('pumps','Pump units / state')]):
            ax=axes[row,col];g=states[states.scenario==family].groupby('condition')
            x=np.arange(4)
            ax.bar(x-.17,g[f'fixed_debit_{resource}'].mean().reindex(CS),.34,label='fixed',color='#9bacba')
            ax.bar(x+.17,g[f'search_debit_{resource}'].mean().reindex(CS),.34,label='search',color='#286b8b')
            ax.set_xticks(x,CS);ax.set_title(family)
            if col==0:ax.set_ylabel(label)
    axes[0,-1].legend(fontsize=8)
    save(fig,'D3_action_resource_use','相同状态两种定稿的当轮实际资源扣减，分别显示救援队任务额度与泵台数，不将不同资源量相加。按状态描述均值，不能将300个状态视为300个独立重复；来源控制器决定所取状态与候选分布。',['state_pairs.csv'])
    finish()


def recovery(run,repair=None):
    folder=run/'analysis';check=json.loads((folder/'verification.json').read_text());assert check['replay_ok'] and check['warmup_equality_verified']
    plan=json.loads((run/'plan.json').read_text(encoding='utf-8'));rounds=pd.read_csv(folder/'round_metrics.csv');pairs=pd.read_csv(folder/'shock_pairs.csv')
    effects=pd.read_csv(folder/'shock_effects.csv');actions=pd.read_csv(folder/'actions.csv')
    save,finish=packet(folder,check['mock']);seeds=plan['seeds']
    fig,ax=plt.subplots(figsize=(9,4));ax.set_xlim(-.5,2.5);ax.set_ylim(3.5,-.5)
    for i,c in enumerate(CS):
        for j,(kind,unit) in enumerate([('road','roads'),('pump','active pump'),('demand','persons')]):
            d=pairs[(pairs.condition==c)&(pairs.incident==kind)]
            ax.add_patch(plt.Rectangle((j-.48,i-.48),.96,.96,facecolor='#e2f0e9',edgecolor='white'))
            ax.text(j,i,f'{int(d.realized_units.iloc[0])} {unit}\n{int((d.realized_units>0).sum())}/{len(d)} positive',ha='center',va='center',fontsize=10)
    ax.set_xticks(range(3),['ROAD','PUMP','DEMAND']);ax.set_yticks(range(4),CS);ax.set_title('Verified physical exposure after the shared scripted warmup')
    save(fig,'R1_physical_exposure','每个控制器同一种子使用完全相同的程序暖场。ROAD精确新增2路阻断并隔离M基地，PUMP精确损失1台在役泵，DEMAND新增90人；每种冲击逐条核验为正。不同事故单位不作数值大小比较。此处验证处理发生，不表示效果有利或必然恢复。',['shock_pairs.csv','verification.json'])
    fig,axes=plt.subplots(3,3,figsize=(13,10),sharex=True,sharey='row')
    for col,kind in enumerate(['road','pump','demand']):
        for row,(metric,label) in enumerate([('trapped','Extra trapped persons'),('depth_D','Extra D depth (m)'),('access_M_D','Depot-access difference')]):
            ax=axes[row,col]
            for c in CS:
                curves=[]
                for seed in seeds:
                    d=rounds[rounds.episode_id==f'recovery-{kind}-{c}-{seed}'].sort_values('round')
                    b=rounds[rounds.episode_id==f'recovery-none-{c}-{seed}'].sort_values('round')
                    curve=d[metric].astype(float).to_numpy()-b[metric].astype(float).to_numpy();curves.append(curve)
                    ax.plot(range(1,9),curve,color=COLORS[c],alpha=.17,lw=.8)
                ax.plot(range(1,9),np.mean(curves,axis=0),color=COLORS[c],lw=2,label=c)
            ax.axvline(1.5,color='#999',ls='--');ax.axhline(0,color='#bbb',lw=.6)
            if row==0:ax.set_title(kind)
            if col==0:ax.set_ylabel(label)
            if row==2:ax.set_xlabel('Round end')
    axes[0,-1].legend(fontsize=8,ncol=2)
    save(fig,'R2_response_trajectories','事故减同控制器同种子NONE的逐轮差。细线为全部重复，粗线为均值；每行共用刻度。第1轮程序暖场相同，第2轮决策前施加事故。受困、D积水和M到D可达性是不同维度，不能由单一损失或人数恢复代替全部物理恢复。',['round_metrics.csv'])
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,kind in zip(axes,['road','pump','demand']):
        for i,c in enumerate(CS):
            d=pairs[(pairs.condition==c)&(pairs.incident==kind)].sort_values('seed')
            for jitter,(_,r) in zip(np.linspace(-.14,.14,len(d)),d.iterrows()):
                censored=bool(r.recovery_censored);never=bool(r.never_worse_than_none)
                ax.scatter(i+jitter,105 if censored else r.recovery_minutes,marker='^' if censored else ('s' if never else 'o'),
                           facecolors='none' if censored else COLORS[c],edgecolors=COLORS[c],s=45)
        ax.set_xticks(range(4),CS);ax.set_title(kind);ax.set_yticks([15,45,75,105]);ax.set_ylim(5,116);ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Relative recovery / window end (minutes)')
    save(fig,'R3_recovery_window','相对NONE的受困人数及当前中断设施均回到对照及以下并维持至末轮。圆点为观察到先变差后恢复，方点为整个观察窗这两项从未更差；空心三角为105分钟窗末右删失，不能当作实际恢复时间。该定义不等于全面恢复或真实城市恢复常态。',['shock_pairs.csv'])
    fig,axes=plt.subplots(1,3,figsize=(12,4),sharey=True)
    for ax,kind in zip(axes,['road','pump','demand']):
        g=effects[effects.incident==kind].set_index('condition')
        for i,c in enumerate(CS):
            r=g.loc[c];ax.plot([r.ci_low,r.ci_high],[i,i],color=COLORS[c],lw=2);ax.scatter(r.mean_delta,i,color=COLORS[c])
        ax.axvline(0,color='#888',ls='--');ax.set_title(kind);ax.set_xlabel('Incident - NONE: final loss')
    axes[0].set_yticks(range(4),CS);axes[0].invert_yaxis()
    save(fig,'R4_shock_loss','每类事故、每控制器五个配对的损失增量及5000次描述性配对bootstrap区间。各事故独立横轴刻度，未作多重比较校正；需同时看NONE绝对表现及原始人数，较小增量不自动表示整体表现更好。',['shock_effects.csv'])
    seed=seeds[0];fig,axes=plt.subplots(2,8,figsize=(20,5.7))
    short={'issue_alert':'alert','request_support':'support','power_control':'power','deploy_pump':'pump','road_control':'road','dispatch_rescue':'rescue','open_shelter':'shelter','evacuate':'evacuate','reroute':'reroute'}
    for row,c in enumerate(['RF','MS']):
        part=actions[actions.episode_id==f'recovery-road-{c}-{seed}']
        for col,rnd in enumerate(range(1,9)):
            ax=axes[row,col];ax.axis('off');ax.set_title(f'{c} / R{rnd}',fontsize=10)
            if rnd==1:body='Shared script:\nalert +1\npump D x1\nopen S1'
            else:
                g=part[part['round']==rnd]
                lines=[f"{short.get(r.action,r.action)} {r.target if pd.notna(r.target) else '-'} x{r.amount}"+
                       (f"\n{r['mode']}" if pd.notna(r['mode']) else '') for _,r in g.iterrows()]
                body='\n\n'.join(lines) if lines else '(no selected action)'
            ax.text(.01,.96,body,fontsize=7.5,ha='left',va='top',transform=ax.transAxes)
    save(fig,'R5_fixed_road_actions',f'预先固定种子{seed}，ROAD分支RF与MS真实执行动作；离线验收使用0，正式使用21。第1轮为共同程序暖场。每列只表示所在决策轮，没有虚构执行时长、动机或对话；单项动作amount不同，数量不等于资源投入。',['actions.csv'])
    if repair is not None:
        repaired=pd.read_csv(repair/'episode_detail.csv');assert json.loads((repair/'verification.json').read_text())['replay_ok']
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for ax,c in zip(axes,['RF','RS']):
            d=repaired[(repaired.condition==c)&(repaired.incident=='road')].sort_values('seed')
            for _,r in d.iterrows():ax.plot([0,1],[r.original_loss,r.loss],color=COLORS[c],alpha=.6,marker='o',lw=1)
            ax.set_xticks([0,1],[c,c+' + opening candidate']);ax.set_title(c+' / same seeds, same exposure');ax.grid(axis='y',alpha=.15)
            ax.text(.5,.75,'5 matched seeds\n(overlapping paths)',ha='center',transform=ax.transAxes,color='#71808c',fontsize=9)
        axes[0].set_ylabel('Final road-incident loss')
        relative=Path(os.path.relpath(repair/'episode_detail.csv',folder)).as_posix()
        save(fig,'R6_candidate_repair','事后探索性规则修复对照，不调用模型。只在M到D断连时优先放入1项合法基地开路候选，交通部门仍最多2项、最终最多4动作，其余角色原样。每线为同种子原规则与修复规则的ROAD轨迹；无冲击对照不变。该规则在观察正式结果后制定，样本不是新留出集，不能当预注册或普遍可迁移的规则优越性证明。',[relative])
    finish()


def main():
    p=argparse.ArgumentParser();p.add_argument('--diagnostic',type=Path,default=ROOT/'runs/search_diagnostic_v2');p.add_argument('--recovery',type=Path);p.add_argument('--repair',type=Path);a=p.parse_args()
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
    diagnostic(a.diagnostic.resolve())
    if a.recovery:recovery(a.recovery.resolve(),a.repair.resolve() if a.repair else None)


if __name__=='__main__':main()
