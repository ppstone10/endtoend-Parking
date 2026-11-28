"""小时级训练银行的准备、短预检和显式正式采集入口；不自动训练。"""
from __future__ import annotations
import time
PROCESS_STARTED=time.perf_counter()

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import neural_exploration_common as common
from experiments import shared_selection_cache as cache
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import SOURCE,write
from experiments.shared_planner_bank import read_training_tasks
from training.shared_planner_data import parent_partition,trajectory_fingerprint


def prepare(source,output):
    output.mkdir(parents=True,exist_ok=False)
    parent=base.read(source/'plan.json')
    metadata,starts,manifest=read_training_tasks()
    excluded={e['metadata']['task_id'] for e in parent['B_parents'] if e['partition']=='holdout'}
    excluded.update(e['metadata']['task_id'] for e in parent['B_independent'])
    extra_paths=[source.parent/'neural-exploration-extensions-20261124/B/plan.json',
                 source.parent/'shared-selection-confidence-20261124/plan.json']
    for path in extra_paths:
        if path.exists():
            data=base.read(path)
            excluded.update(e['metadata']['task_id'] for e in data.get('B_independent',data.get('independent',[])))
    original=base.read(SOURCE/'report.json')
    forbidden=excluded|{r['parent_id'] for r in original['episodes']}
    parents,independent=[],[]
    for scene in ('S4_','S8_'):
        for partition in ('fit','holdout'):
            choices=sorted((i for i,m in enumerate(metadata) if m['scene_name'].startswith(scene)
                and 'recovery' not in m and m['task_id'] not in forbidden and parent_partition(m['task_id'])==partition),
                key=lambda i:base.hashlib.sha256(('rolling-calibration-v1|'+metadata[i]['task_id']).encode()).hexdigest())
            count=16 if partition=='fit' else 6
            assert len(choices)>=count,(scene,partition,len(choices))
            for rank,index in enumerate(choices[:count]):
                row=dict(scope='training',index=index,root_seed=int(manifest['seed']),metadata=metadata[index],
                         start=starts[index].tolist(),partition=partition)
                (parents if partition=='fit' or rank<4 else independent).append(row)
    assert len(parents)==40 and len(independent)==4
    assert len({e['metadata']['task_id'] for e in parents+independent})==44
    write(output/'excluded-parent-ids.json',sorted(excluded))
    hashes={name:base.digest(name) for name in parent['hashes'] if Path(name).suffix in ('.py','.pt','.npz')}
    for name,sha in parent['hashes'].items():
        if Path(name).suffix in ('.pt','.npz'):assert base.digest(name)==sha
    files=[Path(__file__),Path('experiments/shared_selection_cache.py'),Path('scripts/run_shared_selection_expanded.ps1'),
           source/'plan.json',source/'B/bank.json',source/'B/independent-review.json',output/'excluded-parent-ids.json']
    files.extend(p for p in extra_paths if p.exists())
    hashes.update({str(p.resolve()):base.digest(p) for p in files})
    contract=Path('spec/shared_selection_expanded_bank.md')
    contracts={str(contract.resolve()):base.digest(contract)}
    for name in [*hashes,*contracts]:
        path=Path(name)
        if path.suffix in ('.py','.ps1','.md'):
            target=output/'source-snapshot'/path.resolve().relative_to(Path.cwd())
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
    plan=dict(schema='shared-selection-expanded-plan-v1',source=str(source.resolve()),protocol=parent['protocol'],
        vehicle=parent['vehicle'],B_parents=parents,B_independent=independent,hashes=hashes,contracts=contracts,
        seconds=14400,preflight_seconds=180,fit_parent_count=32,holdout_parent_count=8,
        reserved_independent_count=4,queries='first,middle,third_last,last_unique',input_cache_schema='same-forward-v1',
        formal_requires_explicit_hour_job_instruction=True,S9_read=False,automatic_training=False)
    write(output/'plan.json',plan)
    write(output/'readiness.json',dict(status='prepared_not_preflighted',plan_sha256=base.digest(output/'plan.json')))
    print(dict(status='prepared',parents=40,reserved=4,output=str(output)),flush=True)


def collect(output,preflight,activity_source=None):
    with scheduler_lock():
        plan=base.read(output/'plan.json')
        for name,sha in plan['hashes'].items():assert base.digest(name)==sha,name
        for name,sha in plan['contracts'].items():
            snapshot=output/'source-snapshot'/Path(name).relative_to(Path.cwd())
            assert base.digest(snapshot)==sha
        carried=base.read(activity_source)['used_seconds'] if activity_source else 0.
        if preflight:
            assert activity_source is not None,'短预检必须继承本任务最新活动账本'
            limit=min(plan['preflight_seconds'],2400-carried)
            if limit<=0:raise TimeoutError('本任务短预检预算已耗尽')
            previous=0.
        else:
            ready=base.read(output/'readiness.json')
            assert ready['preflight_verified'] and ready['plan_sha256']==base.digest(output/'plan.json')
            limit=plan['seconds']
            execution=output/'B/execution.json'
            previous=base.read(execution)['active_elapsed_seconds'] if execution.exists() else 0.
        captured=[]
        class StageBudget(common.Budget):
            def __init__(self,root,out):
                super().__init__(root,out)
                self.limit=limit
                self.used=previous+time.perf_counter()-PROCESS_STARTED
                captured.append(self)
        try:
            with patch.object(common,'Budget',StageBudget): cache.collect(output,preflight=preflight)
            suffix='-preflight' if preflight else ''
            bank_path=output/f'B/bank{suffix}.json'
            bank=base.read(bank_path)
            bank.update(schema='shared-selection-rolling-bank-v2',input_cache_schema='same-forward-v1',
                        query_policy=plan['queries'],fit_parent_count=sum(e['partition']=='fit' for e in (plan['B_parents'][:1] if preflight else plan['B_parents'])))
            for group in bank['groups']:group['input_cache_unit']=group['outcomes'][0]['key']
            write(bank_path,bank)
            review_path=output/f'B/independent-review{suffix}.json'
            review=base.read(review_path)
            review.update(bank_sha256=base.digest(bank_path),input_cache_verified=True)
            write(review_path,review)
            if preflight:
                write(output/'readiness.json',dict(status='ready_for_user_formal_run',preflight_verified=True,
                    plan_sha256=base.digest(output/'plan.json'),preflight_review_sha256=base.digest(review_path),
                    formal_started=False,preflight_units=bank['count']))
            else:
                assert len(bank['parents'])==40
                assert len({g['parent_id'] for g in bank['groups'] if g['partition']=='fit'})==32
                assert len({g['parent_id'] for g in bank['groups'] if g['partition']=='holdout'})==8
                write(output/'completion.json',dict(status='audited',parent_count=40,units=bank['count'],
                    frames=len(bank['groups']),bank_sha256=base.digest(bank_path),review_sha256=base.digest(review_path),
                    training_started=False,S9_read=False))
        finally:
            elapsed=captured[-1].elapsed() if captured else time.perf_counter()-PROCESS_STARTED
            if captured:captured[-1].save()
            if preflight:
                write(output/'preflight-activity.json',dict(used_seconds=carried+elapsed,source_used_seconds=carried,
                    current_seconds=elapsed,limit_seconds=2400,source_activity_sha256=base.digest(activity_source)))
            else:write(output/'formal-activity.json',dict(active_elapsed_seconds=elapsed,limit_seconds=plan['seconds']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','preflight','collect'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--activity-source',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.mode=='prepare':
        if args.source is None:parser.error('prepare需要--source')
        prepare(args.source,args.output)
    else:collect(args.output,args.mode=='preflight',args.activity_source)
