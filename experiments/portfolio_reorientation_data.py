"""在独立训练父任务验证双向缓转候选，保留完整后续结果。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_selective_value as selective
from experiments import portfolio_selective_calibration as calibration
from experiments import portfolio_recovery_witness as witness
from experiments import portfolio_continuation as replay
from experiments import portfolio_preference as preference
from experiments import portfolio_preference_data as collection
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import portfolio_failure_attribution as attribution
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from planner import RectangleFootprintCollisionChecker
from runtime import TerminalChecker
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


def eligible(index, options):
    threshold=max(.08,.3*options[index]['features'][9])
    return [j for j,c in enumerate(options) if j!=index and (
        c['features'][9]>=threshold or c['features'][10]>=.03)]


def collect(task,data,manifest,vehicle,models,head,protocol,budget):
    index=task['index']
    result,source,_,goal=selective.execute(index,data,manifest,vehicle,models,head,protocol,budget,replay.RecordingSource)
    assert result.success==task['success']
    snapshot=source.snapshots[0]
    archived=next(f for f in task['frames'] if f['step']==0)
    options=[dict(c) for c in archived['candidates']]
    restored=reconstruct_dataset_task(data['task_meta'][index],root_seed=int(manifest['seed']),vehicle=vehicle)
    env=restored.task.scene.env
    args=dict(vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
        terminal=TerminalChecker(restored.tol_pos,restored.tol_yaw),env=env,replan_every=10,
        **vehicle.collision_kwargs(),collision_checker=RectangleFootprintCollisionChecker(env,
            vehicle_length=vehicle.length,vehicle_width=vehicle.width,collision_margin=0.,
            resolution=vehicle.collision_check_resolution))
    points=short.occupied_in_world(snapshot.bev,snapshot.state)
    for omega in (-.15,.15):
        budget.check()
        arm=f'rotate-{omega}'
        path=witness.reference(snapshot,vehicle,0.,omega)
        with patch.object(snapshot.mpc,'nominal_preview',True):
            poses=short.preview_candidate(snapshot.mpc,snapshot.state,path)
        feature=short.risk_features(points,poses,goal,path,vehicle.length,vehicle.width)
        branch=replay.branch(snapshot,arm,path,models,head,goal,vehicle,args,budget,protocol['max_steps'])
        options.append(dict(arm=arm,features=feature.tolist(),goal_features=collection.goal_features(path.points,goal).tolist(),
            score=float(short.probabilities(*head,feature[None])[0]),success=bool(branch.success),
            collision=bool(branch.collision),failure=branch.failure,steps=branch.steps))
    return dict(index=index,task_id=task['task_id'],scene=task['scene'],success=task['success'],
        frames=[dict(step=0,selected=archived['selected'],candidates=options)])


def run(output,exploration,previous):
    source=paired.read(exploration/'plan.json')
    tasks=paired.read(exploration/'enriched.json')['tasks']
    assert paired.read(previous/'report.json')['status']=='rejected'
    hashes=dict(source['hashes'])
    for path in (Path(__file__),Path(witness.__file__),Path(calibration.__file__),
                 exploration/'enriched.json',previous/'report.json',previous/'plan.json'):
        hashes[str(path.resolve())]=short.sha256(path)
    plan=dict(hashes=hashes,indices=[t['index'] for t in tasks],omega=[-.15,.15],
              intervention='initial_period_only',angular_admission=.03,budget_seconds=5400)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'plan.json').exists() and paired.read(output/'plan.json')!=plan: raise ValueError('Plan changed')
    attribution.verify_hashes(hashes);atomic_write_json(output/'plan.json',plan)
    with exploration_lock(output):
        prior_progress=previous/'execution.json'
        if prior_progress.is_dir():
            prior_progress=prior_progress/'execution.json'
        used=paired.read(output/'execution.json')['active_elapsed_seconds'] if (output/'execution.json').is_file() else paired.read(
            prior_progress)['active_elapsed_seconds']
        budget=full.EvaluationBudget(5400,used,output)
        stamps={name:(Path(name).stat().st_size,Path(name).stat().st_mtime_ns) for name in hashes}
        def verify():
            for name,stamp in stamps.items():
                st=Path(name).stat()
                if (st.st_size,st.st_mtime_ns)!=stamp: raise ValueError('Input changed')
        store=ExplorationStore(output,verify,budget)
        protocol=source['protocol']
        data,manifest=DatasetGenerator.load(replay.TRAIN),load_dataset_manifest(replay.TRAIN)
        vehicle=VehicleConfig(**manifest['vehicle_model'])
        _,models,head=collection.load_models(protocol)
        try:
            for task in tasks:
                store.execute(f'train-{task["index"]}',lambda _,t=task:collect(t,data,manifest,vehicle,models,head,protocol,budget))
            enriched=[verify_unit(output/'units'/f'train-{i}')[0] for i in plan['indices']]
            atomic_write_json(output/'data.json',dict(status='completed',tasks=enriched))
            rows=[]
            with patch.object(preference.ranker,'moving_alternatives',eligible):
                for fold,held in enumerate(preference.folds_for(enriched)):
                    ids={t['task_id'] for t in held}
                    training=[t for t in enriched if t['task_id'] not in ids]
                    gate,_=calibration.calibrate(training,budget)
                    head_=selective.fit_ensemble(training,False,budget)
                    rows.extend(preference.assess(held,lambda options:calibration.decide(head_,options,gate)))
                    print('ROTATION FOLD',fold,gate,preference.summary(rows),flush=True)
            coverage=[t['index'] for t in enriched if not t['success'] and any(
                c['success'] for c in t['frames'][0]['candidates'] if c['arm'].startswith('rotate-'))]
            metrics=preference.summary(rows)
            qualified=metrics['first_recovered']>=3 and metrics['first_lost']==0
            atomic_write_json(output/'report.json',dict(status='completed',qualified=qualified,metrics=metrics,
                rotation_recovers=coverage,policies=rows,cumulative_seconds=budget.elapsed(),promoted=False,
                scope='train_parents_only_no_validation_screen'))
            print('ROTATION RESULT',metrics,'coverage',coverage,flush=True)
        finally:
            budget.save();attribution.verify_hashes(hashes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--exploration',type=Path,default=full.ROOT/'portfolio-selective-value-20261120')
    parser.add_argument('--previous',type=Path,default=full.ROOT/'portfolio-selective-calibration-20261120')
    args=parser.parse_args();torch.set_num_threads(1)
    run(args.output,args.exploration,args.previous)
