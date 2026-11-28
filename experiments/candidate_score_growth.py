"""Prepare/preflight an explicitly authorized long layout-growth experiment."""
from __future__ import annotations
import time
PROCESS_STARTED=time.perf_counter()

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import shared_selection_expanded as expanded
from experiments import neural_exploration_common as common
from experiments import exploration_store as storage
from experiments.neural_ab_workers import SOURCE,write
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.rolling_score_execution import compare_identity
from experiments import candidate_preference_execution as runtime
from experiments.neural_exploration_common import audit_units
from sim import TaskSampler,TaskType,Maneuver,NoiseLevel,VehicleConfig
from training.shared_planner_data import parent_partition
from training import candidate_sequence_fit as inputs
from training import candidate_preference as preference


SEED=2026112501
SOURCE_BANK=Path('runs/verification/shared-selection-expanded-20261124')


def physical_fingerprints(task,goal):
    geometry=dict(world_size=task.scene.env.world_size,obstacles=sorted(
        [dict(shape=type(o).__name__,**asdict(o)) for o in task.scene.env.obstacles],key=lambda o:json.dumps(o,sort_keys=True)))
    def digest(value):return base.hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    # IDs/noise RNG are excluded: renaming or resampling sensor noise is not a new physical task.
    physical=dict(geometry=geometry,start=np.round(task.start.to_array(),6).tolist(),
        goal={k:round(float(v),6) for k,v in goal.to_metadata().items() if k in ('x','y','yaw','tol_pos','tol_yaw')})
    return digest(physical),digest(geometry)


class GrowthBudget(base.old.RunBudget):
    def __init__(self,root,output,seconds,used):
        super().__init__(output,seconds,used=used)
        self.root=root

    def check(self):
        super().check()
        if (self.root/'STOP').exists():raise RuntimeError('pipeline STOP')


def generate_layouts(parent):
    vehicle=VehicleConfig(**parent['vehicle'])
    sampler=TaskSampler(seed=SEED,vehicle_length=vehicle.length,vehicle_width=vehicle.width,collision_margin=vehicle.collision_margin)
    blocked={e['metadata']['task_id'] for e in parent['B_parents']+parent['B_independent']}
    blocked.update(r['parent_id'] for r in base.read(SOURCE/'report.json')['episodes'])
    physical_blocked=set()
    for entry in parent['B_parents']+parent['B_independent']:
        original=reconstruct_dataset_task(entry['metadata'],root_seed=entry['root_seed'],vehicle=vehicle)
        task_goal=next(g for g in ((original.task.goal,) if original.task.goal is not None else original.task.candidate_goals)
            if g.spot_id==entry['metadata']['dataset']['selected_goal']['spot_id'])
        physical_blocked.add(physical_fingerprints(original.task,task_goal)[0])
    shards=[[],[]]
    inventory=[]
    for scene_index,scene in enumerate(('S4_dump_area','S8_weigh_station')):
        templates=sorted((e['metadata'] for e in parent['B_parents'] if e['metadata']['scene_name']==scene),
            key=lambda m:base.hashlib.sha256(('growth-template-v1|'+m['task_id']).encode()).hexdigest())
        accepted={'fit':[],'holdout':[]}
        for attempt in range(1000):
            if len(accepted['fit'])==32 and len(accepted['holdout'])==8:break
            template=templates[attempt%len(templates)]
            difficulty=template['difficulty']
            index=700000+scene_index*10000+attempt
            task=sampler.sample(scene,TaskType(template['task_type']),index,
                maneuver=Maneuver(difficulty['maneuver']),adjacent_occupancy=int(difficulty['adjacent_occupancy']),
                noise_level=NoiseLevel(difficulty['noise_level']))
            goal=task.goal if task.goal is not None else min(task.candidate_goals,
                key=lambda g:(np.hypot(g.x-task.start.x,g.y-task.start.y),g.spot_id))
            metadata=task.to_metadata()
            metadata['dataset']=dict(vehicle_model=vehicle.to_metadata(),selected_goal=goal.to_metadata(),
                goal_policy='fixed-nearest-start-no-planner')
            task_id=metadata['task_id']
            assert task_id not in blocked
            partition=parent_partition(task_id)
            needed=32 if partition=='fit' else 8
            physical,geometry=physical_fingerprints(task,goal)
            retained=len(accepted[partition])<needed and physical not in physical_blocked
            reason='physical_duplicate' if physical in physical_blocked else 'quota' if not retained else 'accepted'
            inventory.append(dict(task_id=task_id,index=index,partition=partition,retained=retained,reason=reason,
                physical_fingerprint=physical,environment_fingerprint=geometry))
            if retained:
                reconstruct_dataset_task(metadata,root_seed=SEED,vehicle=vehicle)
                accepted[partition].append(dict(scope='generated_training',index=index,root_seed=SEED,metadata=metadata,
                    start=task.start.to_array().tolist(),partition=partition,template_id=template['task_id'],
                    physical_fingerprint=physical,environment_fingerprint=geometry))
                blocked.add(task_id)
                physical_blocked.add(physical)
        assert len(accepted['fit'])==32 and len(accepted['holdout'])==8
        for shard in range(2):
            shards[shard].extend(accepted['fit'][shard*16:(shard+1)*16])
            shards[shard].extend(accepted['holdout'][shard*4:(shard+1)*4])
    assert len({e['metadata']['task_id'] for s in shards for e in s})==80
    return shards,inventory


def snapshot_contracts(root,contracts):
    for name,sha in contracts.items():
        target=root/'source-snapshot'/Path(name).relative_to(Path.cwd())
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(name,target)
        assert base.digest(target)==sha


def prepare(output,activity_source):
    parent=base.read(SOURCE_BANK/'plan.json')
    shards,inventory=generate_layouts(parent)
    output.mkdir(parents=True,exist_ok=False)
    hashes=dict(parent['hashes'])
    files=[Path(__file__),Path('experiments/candidate_score_growth_learning.py'),Path('scripts/run_candidate_score_growth.ps1'),
        Path('training/candidate_sequence_inputs.py'),Path('training/candidate_sequence_fit.py'),Path('training/candidate_preference.py'),
        Path('experiments/candidate_preference_execution.py'),Path('experiments/candidate_sequence_study.py'),
        Path('experiments/candidate_sequence_execution.py'),Path('training/rolling_score_fit.py'),
        Path('experiments/rolling_score_diagnosis.py'),Path('experiments/rolling_score_execution.py'),
        Path('experiments/shared_selection_confidence.py'),SOURCE/'report.json',activity_source]
    files += [SOURCE_BANK/n for n in ('plan.json','B/bank.json','B/independent-review.json','completion.json','acceptance-review.json')]
    files += [SOURCE_BANK/'B/units'/r['key']/'completed.json' for r in base.read(SOURCE_BANK/'B/independent-review.json')['units']]
    hashes.update({str(p.resolve()):base.digest(p) for p in files})
    assert all(base.digest(p)==sha for p,sha in hashes.items())
    contracts={str(Path(n).resolve()):base.digest(n) for n in ('spec/shared_selection_expanded_bank.md',
        'spec/candidate_sequence_score.md','spec/candidate_score_data_growth.md')}
    snapshot_contracts(output,contracts)
    for name in hashes:
        if Path(name).suffix in ('.py','.ps1'):
            target=output/'source-snapshot'/Path(name).relative_to(Path.cwd())
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(name,target)
    write(output/'generation-inventory.json',inventory)
    plan=dict(schema='candidate-score-growth-pipeline-v1',source=str(SOURCE_BANK.resolve()),hashes=hashes,contracts=contracts,
        root_seed=SEED,seconds=32400,short_seconds=2400,B_parents=[e for s in shards for e in s],
        B_independent=parent['B_independent'],old_parents=parent['B_parents'],protocol=parent['protocol'],vehicle=parent['vehicle'],
        carried_seconds=base.read(activity_source)['active_elapsed_seconds'],activity_source=str(activity_source.resolve()),
        fixed_model='candidate-bev-relative-preference-v1',fit_sizes=[32,64,96],new_holdout_parents=16,
        default_changed=False,S9_read=False,formal_requires_specific_authorization=True)
    write(output/'plan.json',plan)
    for index,entries in enumerate(shards):
        child=output/f'shard-{index+1}'
        child.mkdir()
        snapshot_contracts(child,contracts)
        child_plan=dict(parent,schema='shared-selection-growth-shard-v1',source=str(SOURCE_BANK.resolve()),
            B_parents=entries,B_independent=parent['B_independent'],hashes=hashes,contracts=contracts,seconds=14400,
            preflight_seconds=300,queries='first,middle,third_last,last_unique',automatic_training=False)
        write(child/'plan.json',child_plan)
        write(child/'readiness.json',dict(status='prepared_not_preflighted',plan_sha256=base.digest(child/'plan.json')))
    write(output/'readiness.json',dict(status='prepared_not_preflighted',formal_started=False,plan_sha256=base.digest(output/'plan.json')))


def verify_plan(root):
    plan=base.read(root/'plan.json')
    assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
    for name,sha in plan['contracts'].items():
        assert base.digest(root/'source-snapshot'/Path(name).relative_to(Path.cwd()))==sha
    for index in (1,2):
        child=base.read(root/f'shard-{index}/plan.json')
        assert child['B_parents']==plan['B_parents'][(index-1)*40:index*40]
        assert child['B_independent']==plan['B_independent'] and child['hashes']==plan['hashes']
    return plan


def collect_with_outer_budget(child,budget,*,preflight,activity_source=None):
    original=common.Budget.check
    def check(inner):
        original(inner)
        budget.check()
    # Each child owns its elapsed time; the outer clock also covers all inter-stage work.
    with patch.object(common.Budget,'check',check),patch.object(expanded,'PROCESS_STARTED',time.perf_counter()):
        expanded.collect(child,preflight,activity_source)


def preflight(root):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    plan=verify_plan(root)
    directory=root/'preparation'
    directory.mkdir(exist_ok=False)
    budget=GrowthBudget(root,directory,2400,plan['carried_seconds']+time.perf_counter()-PROCESS_STARTED)
    try:
        with scheduler_lock():
            groups=inputs.load_fit_groups(Path(plan['source']),budget)
            score=preference.initialize(groups,base.old.short.load_head(base.old.full.HEAD)).eval()
            models,vehicle=base.Models(plan['protocol']),VehicleConfig(**plan['vehicle'])
            identity=directory/'identity'
            identity.mkdir()
            entry=plan['old_parents'][0]
            key=f"parent-{entry['index']}-zero"
            with storage.exploration_lock(identity):
                store=storage.ExplorationStore(identity,lambda:verify_plan(root),budget)
                row,_=store.execute(key,lambda _:runtime.execute(entry,models,vehicle,budget,score))
                original,_=storage.verify_unit(Path(plan['source'])/'B/units'/f"parent-{entry['index']}-baseline")
                compare_identity(row,original)
            audit_units(root,identity,budget,lambda:verify_plan(root),[dict(key=key,entry=entry)],
                lambda i,r:runtime.audit(i['entry'],r,models,vehicle,budget,score),preflight=False)
        for index in (1,2):
            write(directory/'activity.json',dict(used_seconds=budget.elapsed(),limit_seconds=2400))
            collect_with_outer_budget(root/f'shard-{index}',budget,preflight=True,activity_source=directory/'activity.json')
        verify_plan(root)
        write(root/'readiness.json',dict(status='ready_for_user_formal_run',preflight_verified=True,formal_started=False,
            plan_sha256=base.digest(root/'plan.json'),short_active_seconds=budget.elapsed(),runtime_identity_verified=True,
            measured_preflight_units=11,full_replays=11))
    finally:
        budget.save()
        write(directory/'activity.json',dict(used_seconds=budget.elapsed(),limit_seconds=2400))


def formal(root):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    plan=verify_plan(root)
    ready=base.read(root/'readiness.json')
    assert ready['preflight_verified'] and ready['plan_sha256']==base.digest(root/'plan.json')
    assert not (root/'formal-start.json').exists(), 'no automatic rerun; inspect preserved state'
    with (root/'formal-start.json').open('x',encoding='utf-8') as stream:
        json.dump(dict(plan_sha256=base.digest(root/'plan.json'),operator='explicit_formal_entry'),stream)
    write(root/'readiness.json',dict(ready,status='running',formal_started=True))
    used=base.read(root/'preparation/activity.json')['used_seconds']
    budget=GrowthBudget(root,root,plan['seconds'],used+time.perf_counter()-PROCESS_STARTED)
    try:
        for index in (1,2):
            budget.check()
            collect_with_outer_budget(root/f'shard-{index}',budget,preflight=False)
        from experiments.candidate_score_growth_learning import run_learning
        with scheduler_lock():
            result=run_learning(root,plan,budget)
        verify_plan(root)
        write(root/'pipeline-report.json',dict(status='completed',learning=result,candidate_adopted=False,
            trajectory_weights_updated=False,S9_read=False,active_elapsed_seconds=budget.elapsed(),plan_sha256=base.digest(root/'plan.json')))
    except BaseException as exc:
        write(root/'error.json',dict(type=type(exc).__name__,error=str(exc)))
        raise
    finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','preflight','run'))
    parser.add_argument('--root',type=Path,default=Path('runs/verification/candidate-score-growth-20261125'))
    parser.add_argument('--activity-source',type=Path,default=Path('runs/verification/candidate-preference-exploration-20261125/execution.json'))
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.root,args.activity_source)
    elif args.mode=='preflight':preflight(args.root)
    else:formal(args.root)
