"""固定25组参考在三个控制种子下的离线恢复覆盖；不改在线策略。"""

import argparse
from pathlib import Path

import torch

from dataset import DatasetGenerator
from experiments import portfolio_recovery_witness as witness
from experiments import portfolio_selective_value as selective
from experiments import portfolio_continuation as replay
from experiments import portfolio_preference_data as collection
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import portfolio_failure_attribution as attribution
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest,reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore,exploration_lock,verify_unit
from planner import RectangleFootprintCollisionChecker
from runtime import TerminalChecker
from sim import DifferentialDriveModel,VehicleConfig
from training.reporting import atomic_write_json


def run(output,previous):
    source=full.ROOT/'portfolio-recovery-witness-20261120'
    original=paired.read(source/'report.json');old_plan=paired.read(source/'plan.json')
    for i,row in enumerate(original['rows']): assert verify_unit(source/'units'/f'probe-{i}')[0]==row
    baseline=paired.read(replay.BASE/'plan.json');protocol=baseline['protocol']
    hashes={**old_plan['hashes'],str(Path(__file__).resolve()):short.sha256(Path(__file__))}
    for path in (source/'report.json',source/'plan.json',previous/'report.json',previous/'plan.json'):
        hashes[str(path.resolve())]=short.sha256(path)
    plan=dict(hashes=hashes,controls=old_plan['controls'],seeds=[1,2],reused_seed=0,
              budget_seconds=5400,scope='only_task_172_offline_robustness')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'plan.json').exists() and paired.read(output/'plan.json')!=plan: raise ValueError('Plan changed')
    atomic_write_json(output/'plan.json',plan);attribution.verify_hashes(hashes)
    with exploration_lock(output):
        used=paired.read(output/'execution.json')['active_elapsed_seconds'] if (output/'execution.json').exists() else paired.read(previous/'execution.json')['active_elapsed_seconds']
        budget=full.EvaluationBudget(5400,used,output)
        store=ExplorationStore(output,lambda:None,budget)
        data=DatasetGenerator.load(Path(protocol['data']));manifest=load_dataset_manifest(Path(protocol['data']))
        vehicle=VehicleConfig(**manifest['vehicle_model']);_,models,head=collection.load_models(protocol)
        task=reconstruct_dataset_task(data['task_meta'][172],root_seed=int(manifest['seed']),vehicle=vehicle)
        env=task.task.scene.env
        args=dict(vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
            terminal=TerminalChecker(task.tol_pos,task.tol_yaw),env=env,replan_every=10,**vehicle.collision_kwargs(),
            collision_checker=RectangleFootprintCollisionChecker(env,vehicle_length=vehicle.length,
                vehicle_width=vehicle.width,collision_margin=0.,resolution=vehicle.collision_check_resolution))
        baselines={}
        try:
            for seed in plan['seeds']:
                result,source_,_,goal=selective.execute(172,data,manifest,vehicle,models,head,
                    dict(protocol,control_seed=seed),budget,replay.RecordingSource)
                baselines[str(seed)]=dict(success=bool(result.success),collision=bool(result.collision),steps=result.steps)
                snapshot=source_.snapshots[0]
                for i,(v,w) in enumerate(plan['controls']):
                    def evaluate(_):
                        branch=replay.branch(snapshot,f'primitive-{i}',witness.reference(snapshot,vehicle,v,w),
                            models,head,goal,vehicle,args,budget,600)
                        return dict(seed=seed,v=v,omega=w,**replay.summarize(branch,snapshot.state,goal))
                    store.execute(f'seed-{seed}-probe-{i}',evaluate)
            rows=[dict(seed=0,**row) for row in original['rows']]+[
                verify_unit(output/'units'/f'seed-{seed}-probe-{i}')[0] for seed in plan['seeds'] for i in range(25)]
            wins={seed:{(r['v'],r['omega']) for r in rows if r['seed']==seed and r['success']} for seed in (0,1,2)}
            common=set.intersection(*wins.values())
            attribution.verify_hashes(hashes)
            atomic_write_json(output/'report.json',dict(status='completed',rows=rows,baselines=baselines,
                winners={str(k):[list(x) for x in sorted(v)] for k,v in wins.items()},common=[list(x) for x in sorted(common)],
                reused=25,new_branches=50,cumulative_seconds=budget.elapsed(),scope='offline_only_no_promotion'))
            print('COMMON',common,'WINS',wins,flush=True)
        finally: budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--previous',type=Path,default=full.ROOT/'portfolio-cell-clear-full-20261120')
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.previous)
