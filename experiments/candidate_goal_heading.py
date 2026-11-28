"""One explicit goal-heading feature comparison with the original additive readout."""
from __future__ import annotations
import time
PROCESS_STARTED=time.perf_counter()

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.neural_ab_workers import write
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_exploration_common import audit_units
from experiments import candidate_sequence_study as stages
from experiments import candidate_preference_execution as runtime
from experiments.candidate_score_growth_learning import load_partition
from experiments.preference_correction_confirmation import training_weights,eligible_cv
from experiments.preference_probability_audit import CorrectedPreference
from training import candidate_preference as preference
from training import candidate_sequence_fit as inputs
from training.shared_planner_data import parent_partition
from sim import VehicleConfig


ORIGINAL_INITIALIZE=preference.initialize
ORIGINAL_SEQUENCE=runtime.candidate_sequence
CONTRACT=Path('spec/candidate_goal_heading.md')


def append_goal_heading(sequence,state,goal):
    state=np.asarray(state,dtype=np.float32)
    goal=np.asarray(goal,dtype=np.float32)
    if sequence.shape[-2:]!=(62,32) or state.shape[0]<3 or goal.shape!=(3,):
        raise ValueError('invalid heading input schema')
    if not np.isfinite(state).all() or not np.isfinite(goal).all() or not bool(torch.isfinite(sequence).all()):
        raise ValueError('nonfinite heading input')
    relative=goal[2]-state[2]
    c,s=float(np.cos(relative)),float(np.sin(relative))
    sine=sequence[...,2:3,:]*c-sequence[...,3:4,:]*s
    cosine=sequence[...,3:4,:]*c+sequence[...,2:3,:]*s
    return torch.cat((sequence[...,:8,:],sine,cosine,sequence[...,8:,:]),dim=-2)


def sequence_with_heading(points,dt,state,goal,bev,extent,length,width):
    return append_goal_heading(ORIGINAL_SEQUENCE(points,dt,state,goal,bev,extent,length,width),state,goal)


def extend_model(model):
    original=model.candidate.temporal[0]
    assert original.in_channels==62 and original.out_channels==24
    layer=nn.Conv1d(64,24,3,padding=1)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:,:8].copy_(original.weight[:,:8])
        layer.weight[:,10:].copy_(original.weight[:,8:])
        layer.bias.copy_(original.bias)
    model.candidate.temporal[0]=layer
    return model


def initialize(groups,old_head):return extend_model(ORIGINAL_INITIALIZE(groups,old_head))


def train(groups,old_head,budget):
    with patch.object(preference,'initialize',initialize):
        return preference.train(groups,old_head,budget)


def load_groups(bank,budget):
    result=[]
    for group in load_partition(bank,'fit',budget):
        budget.check()
        unit=bank/'B/units'/group['input_cache_unit']
        row,_=storage.verify_unit(unit)
        captured=row['input_cache'][group['frame']['step']]
        sequence=append_goal_heading(group['sequence'],captured['state'],captured['global_goal'])
        result.append(dict(group,sequence=sequence,old_sequence_sha256=group['sequence_sha256'],
            sequence_sha256=base.trajectory_digest(sequence.numpy())))
    return result


def remaining_seconds(primary,secondary,diagnostic,fusion,probability):
    return min(2400-secondary-diagnostic-fusion-120,
        32400-primary-secondary-diagnostic-fusion-probability-120)


def stage_breakthrough(report):
    rows=[r for r in report['rows'] if r['arm']=='new']
    metrics=report['metrics']
    return bool(metrics['parents']==12 and len(rows)==12 and sum(r['success'] for r in rows)>=11
        and not any(r['collision'] for r in rows) and not metrics['introduced_collisions']
        and len(metrics['gains'])-len(metrics['losses'])>=3
        and all(v['new']['success']>=v['old']['success'] and v['new']['collision']<=v['old']['collision']
            for v in metrics['scenes'].values()))


def prepare(primary,fusion,output):
    assert not output.exists()
    assert not (fusion/'fresh-normal').exists()
    original=base.read(fusion/'confirmation-entries.json')
    entries=[e for scene in ('S4_dump_area','S8_weigh_station')
        for e in [item for item in original if item['metadata']['scene_name']==scene][:6]]
    assert len(entries)==len({e['physical_fingerprint']for e in entries})==12
    assert all(parent_partition(e['metadata']['task_id'])=='holdout' for e in entries)
    output.mkdir()
    write(output/'confirmation-entries.json',entries)
    shutil.copyfile(CONTRACT,output/'contract-registration.md')
    paths=[Path(__file__),Path('tests/test_candidate_goal_heading.py'),
        Path('experiments/preference_correction_confirmation.py'),Path('experiments/preference_probability_audit.py'),
        Path('experiments/preference_nonlinear_fusion.py'),Path('experiments/candidate_growth_diagnostics.py'),
        primary/'plan.json',fusion/'confirmation-entries.json',fusion/'completed-fold-review.json',
        output/'confirmation-entries.json',output/'contract-registration.md']
    for path in list(paths):
        if path.suffix!='.py':continue
        target=output/'source-snapshot'/(path.relative_to(Path.cwd()) if path.is_absolute() else path)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        paths.append(target)
    write(output/'registration.json',dict(schema='candidate-goal-heading-registration-v1',
        main_plan_sha256=base.digest(primary/'plan.json'),unique_candidate='heading64_additive_corrected_200',
        hashes={str(p.resolve()):base.digest(p) for p in paths},fresh_cases=12,control_executed=False))


def save_model(path,model,groups):
    torch.save(dict(schema='candidate-goal-heading-v1',sequence_schema='goal-relative-heading-64-v1',
        state=model.state_dict(),trajectory_sha256=base.digest(base.POLICY),
        fit_parent_ids=sorted({g['parent_id']for g in groups})),path)


def reload_model(path):
    record=torch.load(path,map_location='cpu',weights_only=True)
    if record.get('schema')!='candidate-goal-heading-v1' or record.get('sequence_schema')!='goal-relative-heading-64-v1':
        raise ValueError('incompatible heading checkpoint')
    assert record['trajectory_sha256']==base.digest(base.POLICY)
    model=extend_model(preference.CandidatePreference(record['state']['candidate.center'],record['state']['candidate.scale']))
    model.load_state_dict(record['state'])
    return model.eval()


def run(primary,secondary,diagnostic,fusion,output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    assert not (output/'run-start.json').exists(), 'no automatic rerun'
    registration=base.read(output/'registration.json')
    assert registration['main_plan_sha256']==base.digest(primary/'plan.json')
    assert all(base.digest(n)==sha for n,sha in registration['hashes'].items())
    assert base.read(primary/'pipeline-report.json')['status']=='completed'
    assert base.read(secondary/'report.json')['status']=='completed'
    assert base.read(diagnostic/'report.json')['status']=='verified'
    assert base.read(fusion/'completed-fold-review.json')['complete_cv_cannot_pass_zero_introduced_gate']
    assert not (fusion/'fresh-normal').exists()
    main=base.read(primary/'plan.json')
    primary_seconds=base.read(primary/'execution.json')['active_elapsed_seconds']
    secondary_seconds=base.read(secondary/'execution.json')['active_elapsed_seconds']
    diagnostic_seconds=base.read(diagnostic/'report.json')['active_seconds']
    fusion_seconds=base.read(fusion/'execution.json')['active_elapsed_seconds']
    probability_seconds=base.read(Path('runs/verification/preference-probability-audit-20261125/report.json'))['active_seconds']
    limit=remaining_seconds(primary_seconds,secondary_seconds,diagnostic_seconds,fusion_seconds,probability_seconds)
    write(output/'run-start.json',dict(registration_sha256=base.digest(output/'registration.json')))
    if limit<180:
        write(output/'report.json',dict(status='needs_run_plan',reason='remaining_cumulative_budget',stage_breakthrough=False))
        return
    budget=base.old.RunBudget(output,limit,used=time.perf_counter()-PROCESS_STARTED)
    with scheduler_lock(),patch.object(runtime,'candidate_sequence',sequence_with_heading):
        banks=[Path(main['source']),primary/'shard-1',primary/'shard-2']
        paths=[primary/n for n in ('execution.json','pipeline-report.json','learning/parent-folds.json')]
        paths += [secondary/'execution.json',secondary/'report.json',diagnostic/'report.json',fusion/'execution.json',
            fusion/'report.json',output/'registration.json']
        paths += [b/n for b in banks for n in ('B/bank.json','B/independent-review.json','completion.json')]
        hashes={**main['hashes'],**registration['hashes'],**{str(p.resolve()):base.digest(p)for p in paths}}
        assert all(base.digest(n)==sha for n,sha in hashes.items())
        entries=base.read(output/'confirmation-entries.json')
        plan=dict(main,schema='candidate-goal-heading-study-v1',hashes=hashes,B_confirmation=entries,seconds=limit,
            carried_additional_seconds=secondary_seconds+diagnostic_seconds+fusion_seconds+120,
            primary_seconds=primary_seconds,probability_seconds=probability_seconds,additional_combined_limit=2400)
        write(output/'plan.json',plan)
        stamps={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns)for n in hashes}
        runtime_bindings={}
        def verify():
            budget.check()
            assert all((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)==v for n,v in stamps.items())
            assert all(base.digest(n)==sha for n,sha in runtime_bindings.items())
        def finish(status,**details):
            verify()
            assert all(base.digest(n)==sha for n,sha in hashes.items())
            write(output/'report.json',dict(status=status,candidate_adopted=False,formal_overall_target_proven=False,
                stage_breakthrough=False,trajectory_weights_updated=False,
                additional_combined_seconds=plan['carried_additional_seconds']+budget.elapsed(),
                total_activity_upper_bound=primary_seconds+probability_seconds+plan['carried_additional_seconds']+budget.elapsed(),**details))
        try:
            groups=[g for b in banks for g in load_groups(b,budget)]
            assert len({g['parent_id']for g in groups})==96
            write(output/'input-manifest.json',[dict(parent_id=g['parent_id'],step=g['frame']['step'],
                original_sha256=g['old_sequence_sha256'],heading_sha256=g['sequence_sha256'],shape=list(g['sequence'].shape))for g in groups])
            assignment=base.read(primary/'learning/parent-folds.json')
            old_head=base.old.short.load_head(base.old.full.HEAD)
            actors,vehicle=base.Models(main['protocol']),VehicleConfig(**main['vehicle'])
            torch.manual_seed(20261125)
            zero=initialize(groups,old_head).eval()
            assert preference.metrics(zero,groups)['switches']==0
            directory=output/'identity'
            directory.mkdir()
            entry=main['old_parents'][0]
            key=f"parent-{entry['index']}-zero"
            with storage.exploration_lock(directory):
                store=storage.ExplorationStore(directory,verify,budget)
                row,_=store.execute(key,lambda _:runtime.execute(entry,actors,vehicle,budget,zero))
                golden,_=storage.verify_unit(banks[0]/'B/units'/f"parent-{entry['index']}-baseline")
                stages.compare_identity(row,golden)
            audit_units(output,directory,budget,verify,[dict(key=key,entry=entry)],
                lambda item,value:runtime.audit(item['entry'],value,actors,vehicle,budget,zero),preflight=False)
            unit=base.read(directory/'units'/key/'completed.json')
            folds=[]
            for fold in range(4):
                training=[g for g in groups if assignment[g['parent_id']]!=fold]
                validation=[g for g in groups if assignment[g['parent_id']]==fold]
                train_ids={g['parent_id']for g in training};valid_ids={g['parent_id']for g in validation}
                assert len(train_ids)==72 and len(valid_ids)==24 and not train_ids&valid_ids
                started=time.perf_counter()
                model,training_report=train(training,old_head,budget)
                seconds=time.perf_counter()-started
                path=output/f'fold-{fold}.pt'
                save_model(path,model,training)
                weights,counts=training_weights(training)
                assert counts==training_report['class_counts']
                score=CorrectedPreference(reload_model(path),weights).eval()
                metrics=preference.metrics(score,validation)
                record=dict(fold=fold,training=training_report,metrics=metrics,baseline=inputs.old.selection_metrics(None,validation),
                    validation_parent_ids=sorted(valid_ids),class_weights=weights.tolist(),checkpoint_sha256=base.digest(path),training_seconds=seconds)
                folds.append(record)
                write(output/f'fold-{fold}-review.json',record)
                write(output/'cv-progress.json',dict(completed_folds=len(folds),folds=4))
                print(f"GOAL HEADING CV {fold}: {metrics['arrived']}/{metrics['collision']} introduced={metrics['introduced']}",flush=True)
                if metrics['introduced_parent_ids']:
                    finish('quality_rejected',reason='introduced_collision_in_completed_fold',completed_folds=len(folds),
                        evaluated_queries=sum(f['metrics']['queries']for f in folds),confirmation=None)
                    return
                if fold==0:
                    estimate=budget.elapsed()+seconds*4*1.5+unit['elapsed_seconds']/row['steps']*600*48*1.5+180
                    write(output/'preflight.json',dict(expected_total_seconds=estimate,limit_seconds=limit,
                        measured_zero_steps=row['steps'],measured_zero_seconds=unit['elapsed_seconds'],control_units=24,full_replays=24))
                    if estimate>=limit:
                        finish('needs_run_plan',reason='preflight_time_estimate',completed_folds=1,confirmation=None)
                        return
            cv=stages.aggregate([f['metrics']for f in folds])
            baseline=inputs.old.selection_metrics(None,groups)
            eligible=eligible_cv(cv,baseline)
            candidate=None
            if eligible:
                model,full_report=train(groups,old_head,budget)
                candidate=output/'candidate.pt'
                save_model(candidate,model,groups)
                weights,_=training_weights(groups)
                score=CorrectedPreference(reload_model(candidate),weights).eval()
                write(output/'full-fit.json',dict(full_report,class_weights=weights.tolist(),checkpoint_sha256=base.digest(candidate)))
            write(output/'selection.json',dict(eligible=eligible,cv=cv,baseline=baseline,unique_candidate='heading64_additive_corrected_200',
                parameter_count=sum(p.numel()for p in zero.parameters()),candidate_sha256=base.digest(candidate)if candidate else None))
            confirmation=None
            if eligible:
                runtime_bindings.update({str(p.resolve()):base.digest(p)for p in (candidate,output/'selection.json')})
                write(output/'runtime-bindings.json',runtime_bindings)
                with patch.object(stages,'execution',runtime):
                    confirmation=stages.evaluate(banks[0],output,plan,entries,score,actors,vehicle,budget,verify,'fresh-normal')
            verify()
            assert all(base.digest(n)==sha for n,sha in hashes.items())
            write(output/'report.json',dict(status='completed',cv_eligible=eligible,confirmation=confirmation,
                stage_breakthrough=stage_breakthrough(confirmation)if confirmation else False,
                candidate_adopted=False,formal_overall_target_proven=False,trajectory_weights_updated=False,
                additional_combined_seconds=plan['carried_additional_seconds']+budget.elapsed(),
                total_activity_upper_bound=primary_seconds+probability_seconds+plan['carried_additional_seconds']+budget.elapsed()))
        except BaseException as exc:
            write(output/'error.json',dict(type=type(exc).__name__,error=str(exc)))
            raise
        finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','run'))
    parser.add_argument('--primary',type=Path,default=Path('runs/verification/candidate-score-growth-20261125'))
    parser.add_argument('--secondary',type=Path,default=Path('runs/verification/preference-correction-confirmation-20261125'))
    parser.add_argument('--diagnostic',type=Path,default=Path('runs/verification/candidate-growth-fit-diagnostic-20261125'))
    parser.add_argument('--fusion',type=Path,default=Path('runs/verification/preference-nonlinear-fusion-20261125-v2'))
    parser.add_argument('--output',type=Path,default=Path('runs/verification/candidate-goal-heading-20261125'))
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.primary,args.fusion,args.output)
    else:run(args.primary,args.secondary,args.diagnostic,args.fusion,args.output)
