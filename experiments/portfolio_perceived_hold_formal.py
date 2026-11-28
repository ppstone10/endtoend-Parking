"""用户执行的感知参考保持联合评测；prepare/precheck不启动正式回合。"""

import argparse
from collections import Counter
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_cell_clear_recovery as recovery
from experiments import portfolio_occupancy_study as study
from experiments import portfolio_perceived_plan_probe as probe
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


class FormalBudget:
    """显式用户作业的累计6小时上限；STOP保留所有完成单元。"""
    def __init__(self, output, used, seconds):
        self.output=output;self.used=used;self.limit=seconds
        self.started=time.perf_counter();self.last_save=self.started

    def elapsed(self):return self.used+time.perf_counter()-self.started

    def save(self):
        atomic_write_json(self.output/'execution.json',dict(active_elapsed_seconds=self.elapsed(),budget_seconds=self.limit))
        self.last_save=time.perf_counter()

    def check(self):
        if (self.output/'STOP').exists():raise RuntimeError('STOP：已完成单元保留，需用户显式恢复')
        if self.elapsed()>=self.limit:raise TimeoutError('累计计算上限耗尽，不自动扩大')
        if time.perf_counter()-self.last_save>=30:self.save()


def prepare(output, evidence, smoke):
    protocol,baseline,hashes=study.inputs()
    targets=[i for i,r in baseline.items() if r['meta']['scene_name'] in ('S4_dump_area','S8_weigh_station')]
    for name,expected_n in (('s4',50),('s8',11)):
        source=evidence/f'perceived-plan-{name}'
        report,review=paired.read(source/'report.json'),paired.read(source/'independent-review.json')
        if report['status']!='completed' or review['status']!='passed' or review['units']!=expected_n or report['lost']:
            raise ValueError('区域预检不完整或出现原成功回退')
        successes=report['outcomes'].get('success',0);collisions=report['outcomes'].get('collision',0)
        if successes/expected_n<=.7 or collisions/expected_n>=.1:raise ValueError('区域预检未过原到达/碰撞目标')
        for path in (source/'plan.json',source/'report.json',source/'independent-review.json'):
            hashes[str(path.resolve())]=study.short.sha256(path)
    for path in (Path(__file__),Path(probe.__file__)):
        hashes[str(path.resolve())]=study.short.sha256(path)
    units=([[184,0,'hold'],[290,0,'hold']] if smoke else
        [[i,0,m] for i in range(300) for m in ('baseline','hold')]+
        [[i,s,m] for s in (1,2) for i in targets for m in ('baseline','hold')])
    plan=dict(task='LT-20261120-perceived-hold-joint',hashes=hashes,protocol=protocol,units=units,
        smoke=smoke,budget_seconds=180 if smoke else 21600,
        primary_variable='baseline_vs_first_bev_planned_reference_held',
        unchanged=['networks','risk_head','MPC','tolerances','collision_definition','600_step_limit'],
        scope='Python tracked static simulation; auxiliary method; development data')
    output.mkdir(parents=True,exist_ok=True)
    path=output/'plan.json'
    if path.exists() and paired.read(path)!=plan:raise ValueError('计划或源码漂移；禁止刷新旧目录身份')
    if not path.exists():atomic_write_json(path,plan)
    print('PREPARED',len(units),'units; smoke=',smoke,flush=True)


def precheck(output):
    plan=paired.read(output/'plan.json')
    study.attribution.verify_hashes(plan['hashes'])
    identities=[tuple(u) for u in plan['units']]
    if len(set(identities))!=len(identities) or len(identities)!=(2 if plan['smoke'] else 844):
        raise ValueError('评测身份或分母错误')
    for key in ('data','checkpoint'):
        if not Path(plan['protocol'][key]).is_file():raise ValueError(f'输入缺失：{key}')
    completed=0
    for i,seed,method in identities:
        unit=verify_unit(output/'units'/f'task-{i}-s{seed}-{method}')
        if unit is not None:
            row=unit[0]
            if (row['index'],row['seed'],row['method'])!=(i,seed,method):raise ValueError('已完成单元身份错误')
            completed+=1
    print('PRECHECK PASSED',len(identities),'units;',completed,'verified completed',flush=True)
    return plan


def summaries(rows,smoke):
    groups={}
    for r in rows:
        key=f"seed{r['seed']}/{r['meta']['scene_name']}/{r['method']}"
        groups.setdefault(key,Counter()).update([r['failure'] or 'success'])
    if smoke:return dict(groups=groups,smoke_passed=all(r['success'] for r in rows),formal_gate_passed=False)
    indexed={(r['index'],r['seed'],r['method']):r for r in rows}
    transitions=[];lost=[];gained=[]
    for i,seed,method in indexed:
        if method!='hold':continue
        before,after=indexed[i,seed,'baseline'],indexed[i,seed,'hold']
        if before['success'] and not after['success']:lost.append([i,seed])
        if after['success'] and not before['success']:gained.append([i,seed])
        transitions.append(dict(index=i,seed=seed,before=before['failure'] or 'success',after=after['failure'] or 'success'))
    overall=[r for r in rows if r['seed']==0 and r['method']=='hold']
    target_pass=True
    for seed in (0,1,2):
        for scene in ('S4_dump_area','S8_weigh_station'):
            group=[r for r in rows if r['seed']==seed and r['method']=='hold' and r['meta']['scene_name']==scene]
            target_pass &= sum(r['success'] for r in group)/len(group)>.7 and sum(r['collision'] for r in group)/len(group)<.1
    return dict(groups=groups,lost=lost,gained=gained,transitions=transitions,
        seed0_overall=dict(count=len(overall),outcomes=Counter(r['failure'] or 'success' for r in overall)),
        formal_gate_passed=not lost and target_pass and sum(r['success'] for r in overall)/300>.7
            and sum(r['collision'] for r in overall)/300<.1,
        planning_margin_gate_evaluated=False,production_promoted=False)


def run(output,resume):
    plan=precheck(output)
    if (output/'report.json').exists() and paired.read(output/'report.json')['status']=='completed':
        raise ValueError('作业已完整完成，不重复运行')
    if list((output/'units').glob('task-*/completed.json')) and not resume:
        raise ValueError('恢复必须显式指定--resume')
    with exploration_lock(output):
        used=paired.read(output/'execution.json')['active_elapsed_seconds'] if (output/'execution.json').exists() else 0.
        budget=FormalBudget(output,used,plan['budget_seconds'])
        store=ExplorationStore(output,lambda:study.attribution.verify_hashes(plan['hashes']),budget)
        protocol=plan['protocol'];data_path=Path(protocol['data'])
        data,manifest=DatasetGenerator.load(data_path),load_dataset_manifest(data_path)
        vehicle=VehicleConfig(**manifest['vehicle_model']);_,models,head=study.collection.load_models(protocol)
        baseline=study.full.by_index(paired.read(study.BASE/'report.json')['episodes'])
        rows=[]
        try:
            for i,seed,method in plan['units']:
                def evaluate(attempt):
                    source_type=probe.PerceivedPlanSource if method=='hold' else recovery.CellClearRecoverySource
                    with patch.object(probe.PerceivedPlanSource,'hold',True):
                        result,source,_mpc,_goal=study.selective.execute(i,data,manifest,vehicle,models,head,
                            dict(protocol,control_seed=protocol['control_seed']+seed),budget,source_type)
                    path=source.probe_plan.points if method=='hold' and source.probe_plan is not None else np.empty((0,3))
                    np.savez(attempt/'trajectory.npz',start=data['states'][i],
                        states=np.array([s.to_array() for s in result.record.states]),
                        cmds=np.array([[c.v,c.omega] for c in result.record.cmds]),reference=path)
                    row=dict(index=i,seed=seed,method=method,meta=baseline[i]['meta'],
                        plan=source.probe_status if method=='hold' else None,portfolio_counts=dict(source.counts),
                        selection_ms=source.call_ms,**{k:getattr(result,k) for k in
                            ('success','collision','failure','steps','final_pos_err','final_yaw_err')})
                    if seed==0 and method=='baseline':
                        assert all(row[k]==baseline[i][k] for k in study.full.OUTCOME_KEYS)
                    return row
                row,_=store.execute(f'task-{i}-s{seed}-{method}',evaluate)
                rows.append(row);print(i,seed,method,row['failure'] or 'success',flush=True)
                atomic_write_json(output/'progress.json',dict(completed=len(rows),count=len(plan['units'])))
            atomic_write_json(output/'report.json',dict(status='completed',rows=rows,
                **summaries(rows,plan['smoke']),elapsed_seconds=budget.elapsed()))
        except BaseException as exc:
            atomic_write_json(output/'report.json',dict(status='interrupted',error=str(exc),rows=rows,
                elapsed_seconds=budget.elapsed()))
            raise
        finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--mode',choices=('prepare','precheck','run'),default='precheck')
    parser.add_argument('--evidence',type=Path,default=Path('runs/verification/portfolio-occupancy-filter-20261120'))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.mode=='prepare':prepare(args.output,args.evidence,args.smoke)
    elif args.mode=='precheck':precheck(args.output)
    else:run(args.output,args.resume)
