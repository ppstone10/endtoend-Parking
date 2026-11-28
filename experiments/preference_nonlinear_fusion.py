"""One preregistered nonlinear-fusion fallback; never modifies the primary pipeline."""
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
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.neural_exploration_common import audit_units
from experiments import candidate_sequence_study as stages
from experiments import candidate_preference_execution as runtime
from experiments.candidate_score_growth import physical_fingerprints
from experiments.candidate_score_growth_learning import load_partition
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.preference_probability_audit import CorrectedPreference
from experiments.preference_correction_confirmation import training_weights,eligible_cv
from training import candidate_preference as preference
from training import candidate_sequence_fit as inputs
from training.shared_planner_data import parent_partition
from sim import VehicleConfig,TaskSampler,TaskType,Maneuver,NoiseLevel


ORIGINAL_INITIALIZE=preference.initialize
CONTRACT=Path('spec/preference_nonlinear_fusion.md')


def fused_model(center,scale):
    model=preference.CandidatePreference(center,scale)
    width=model.candidate.output.in_features
    assert width==72
    model.candidate.output=nn.Sequential(nn.Linear(width,48),nn.Tanh(),nn.Linear(48,2))
    with torch.no_grad():
        model.candidate.output[2].weight.zero_()
        model.candidate.output[2].bias.copy_(torch.tensor([0.,2.]))
    return model


def initialize_fused(groups,old_head):
    original=ORIGINAL_INITIALIZE(groups,old_head)
    model=fused_model(original.candidate.center,original.candidate.scale)
    state={k:v for k,v in original.state_dict().items() if not k.startswith('candidate.output.')}
    missing=model.load_state_dict(state,strict=False)
    assert not missing.unexpected_keys and set(missing.missing_keys)=={
        f'candidate.output.{i}.{p}' for i in (0,2) for p in ('weight','bias')}
    return model


def train(groups,old_head,budget):
    with patch.object(preference,'initialize',initialize_fused):
        return preference.train(groups,old_head,budget)


def remaining_budget(primary_seconds,secondary_seconds,diagnostic_seconds,probability_seconds):
    return min(2400-secondary_seconds-diagnostic_seconds,
        32400-primary_seconds-secondary_seconds-diagnostic_seconds-probability_seconds)


def development_eligible(metrics,baseline,corrected_additive):
    return eligible_cv(metrics,baseline) and metrics['arrived']>=corrected_additive['arrived']+4


def stage_breakthrough(report):
    rows=[r for r in report['rows'] if r['arm']=='new']
    metrics=report['metrics']
    return bool(metrics['parents']==16 and len(rows)==16 and sum(r['success'] for r in rows)>=15
        and not any(r['collision'] for r in rows) and not metrics['introduced_collisions']
        and len(metrics['gains'])-len(metrics['losses'])>=4
        and all(v['new']['success']>=v['old']['success'] and v['new']['collision']<=v['old']['collision']
            for v in metrics['scenes'].values()))


def confirmation_entries(main):
    vehicle=VehicleConfig(**main['vehicle'])
    sampler=TaskSampler(seed=2026112502,vehicle_length=vehicle.length,vehicle_width=vehicle.width,
        collision_margin=vehicle.collision_margin)
    blocked=set()
    for entry in main['old_parents']+main['B_parents']+main['B_independent']:
        task=reconstruct_dataset_task(entry['metadata'],root_seed=entry['root_seed'],vehicle=vehicle).task
        goals=(task.goal,) if task.goal is not None else task.candidate_goals
        goal=next(g for g in goals if g.spot_id==entry['metadata']['dataset']['selected_goal']['spot_id'])
        blocked.add(physical_fingerprints(task,goal)[0])
    result=[]
    for scene_index,scene in enumerate(('S4_dump_area','S8_weigh_station')):
        templates=sorted((e['metadata'] for e in main['old_parents']
            if e['metadata']['scene_name']==scene and parent_partition(e['metadata']['task_id'])=='fit'),
            key=lambda e:e['task_id'])
        entries=[]
        for attempt in range(1000):
            if len(entries)==8:break
            template=templates[attempt%len(templates)]
            difficulty=template['difficulty']
            index=800000+scene_index*10000+attempt
            task=sampler.sample(scene,TaskType(template['task_type']),index,
                maneuver=Maneuver(difficulty['maneuver']),adjacent_occupancy=int(difficulty['adjacent_occupancy']),
                noise_level=NoiseLevel(difficulty['noise_level']))
            goal=task.goal if task.goal is not None else min(task.candidate_goals,
                key=lambda g:(np.hypot(g.x-task.start.x,g.y-task.start.y),g.spot_id))
            metadata=task.to_metadata()
            metadata['dataset']=dict(vehicle_model=vehicle.to_metadata(),selected_goal=goal.to_metadata(),
                goal_policy='fixed-nearest-start-no-planner')
            physical,environment=physical_fingerprints(task,goal)
            if parent_partition(metadata['task_id'])!='holdout' or physical in blocked:continue
            reconstruct_dataset_task(metadata,root_seed=2026112502,vehicle=vehicle)
            entries.append(dict(scope='new_normal_confirmation',root_seed=2026112502,index=index,metadata=metadata,
                partition='holdout',start=task.start.to_array().tolist(),physical_fingerprint=physical,
                environment_fingerprint=environment,template_id=template['task_id']))
            blocked.add(physical)
        assert len(entries)==8
        result.extend(entries)
    assert len({e['metadata']['task_id'] for e in result})==16
    return result


def prepare(primary,output):
    assert not output.exists()
    main=base.read(primary/'plan.json')
    entries=confirmation_entries(main)
    output.mkdir()
    write(output/'confirmation-entries.json',entries)
    shutil.copyfile(CONTRACT,output/'contract-registration.md')
    paths=[Path(__file__),Path('tests/test_preference_nonlinear_fusion.py'),
        Path('experiments/preference_correction_confirmation.py'),Path('experiments/preference_probability_audit.py'),
        Path('experiments/candidate_growth_diagnostics.py'),primary/'plan.json',
        output/'confirmation-entries.json',output/'contract-registration.md']
    for path in list(paths):
        if path.suffix!='.py':continue
        snapshot=output/'source-snapshot'/path.relative_to(Path.cwd()) if path.is_absolute() else output/'source-snapshot'/path
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,snapshot)
        paths.append(snapshot)
    write(output/'registration.json',dict(schema='nonlinear-fusion-registration-v1',
        main_plan_sha256=base.digest(primary/'plan.json'),hashes={str(p.resolve()):base.digest(p) for p in paths},
        unique_candidate='fused48_corrected_200',fresh_normal_cases=16,control_executed=False))


def save_model(path,model,groups):
    torch.save(dict(schema='nonlinear-preference-v1',state=model.state_dict(),trajectory_sha256=base.digest(base.POLICY),
        fit_parent_ids=sorted({g['parent_id'] for g in groups})),path)


def reload_model(path):
    data=torch.load(path,map_location='cpu',weights_only=True)
    assert data['schema']=='nonlinear-preference-v1' and data['trajectory_sha256']==base.digest(base.POLICY)
    model=fused_model(data['state']['candidate.center'],data['state']['candidate.scale'])
    model.load_state_dict(data['state'])
    return model.eval()


def run(primary,secondary,diagnostic,output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    assert not (output/'run-start.json').exists(), 'no automatic repeat'
    registration=base.read(output/'registration.json')
    assert registration['main_plan_sha256']==base.digest(primary/'plan.json')
    assert all(base.digest(n)==sha for n,sha in registration['hashes'].items())
    main_report=base.read(primary/'pipeline-report.json')
    secondary_report=base.read(secondary/'report.json')
    diagnostic_report=base.read(diagnostic/'report.json')
    assert main_report['status']=='completed'
    main=base.read(primary/'plan.json')
    prior_closure=main_report['learning']['closure']
    prior_confirmation=secondary_report.get('confirmation')
    reasons=[]
    if prior_closure and prior_closure['status']=='passed':reasons.append('primary_normal_closure_passed')
    if prior_confirmation and prior_confirmation['status']=='passed':reasons.append('corrected_normal_confirmation_passed')
    if secondary_report['status']!='completed':reasons.append('secondary_not_completed')
    if diagnostic_report['status']!='verified':reasons.append('diagnostic_not_verified')
    categories=diagnostic_report['combined']['categories']
    recoverable=categories.get('eligible_one_intervention_recovery_observed',0)
    failed=96-categories.get('baseline_arrived',0)
    if recoverable<8 or 2*recoverable<failed:reasons.append('insufficient_observed_candidate_coverage')
    write(output/'run-start.json',dict(registration_sha256=base.digest(output/'registration.json')))
    if reasons:
        write(output/'report.json',dict(status='skipped',reasons=reasons,stage_breakthrough=False,candidate_adopted=False))
        return
    primary_seconds=base.read(primary/'execution.json')['active_elapsed_seconds']
    secondary_seconds=base.read(secondary/'execution.json')['active_elapsed_seconds']
    # Conservative allowance for diagnostic imports and short auxiliary checks.
    diagnostic_seconds=diagnostic_report['active_seconds']+20
    probability_seconds=base.read(Path('runs/verification/preference-probability-audit-20261125/report.json'))['active_seconds']
    limit=remaining_budget(primary_seconds,secondary_seconds,diagnostic_seconds,probability_seconds)
    if limit<180:
        write(output/'report.json',dict(status='needs_run_plan',reason='remaining_cumulative_budget',stage_breakthrough=False))
        return
    budget=base.old.RunBudget(output,limit,used=time.perf_counter()-PROCESS_STARTED)
    with scheduler_lock():
        banks=[Path(main['source']),primary/'shard-1',primary/'shard-2']
        paths=[primary/n for n in ('execution.json','pipeline-report.json','learning/selection.json','learning/parent-folds.json')]
        paths += [secondary/n for n in ('execution.json','selection.json','report.json')]
        paths += [diagnostic/'report.json',output/'registration.json']
        paths += [b/n for b in banks for n in ('B/bank.json','B/independent-review.json','completion.json')]
        hashes={**main['hashes'],**registration['hashes'],**{str(p.resolve()):base.digest(p) for p in paths}}
        assert all(base.digest(n)==sha for n,sha in hashes.items())
        entries=base.read(output/'confirmation-entries.json')
        plan=dict(main,schema='nonlinear-fusion-study-v1',hashes=hashes,B_confirmation=entries,seconds=limit,
            primary_seconds=primary_seconds,secondary_seconds=secondary_seconds,diagnostic_seconds=diagnostic_seconds,
            probability_seconds=probability_seconds,additional_combined_limit=2400)
        write(output/'plan.json',plan)
        stamps={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns) for n in hashes}
        runtime_bindings={}
        def verify():
            budget.check()
            assert all((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)==v for n,v in stamps.items())
            assert all(base.digest(n)==sha for n,sha in runtime_bindings.items())
        try:
            groups=[g for b in banks for g in load_partition(b,'fit',budget)]
            assert len({g['parent_id'] for g in groups})==96
            assignment=base.read(primary/'learning/parent-folds.json')
            old_head=base.old.short.load_head(base.old.full.HEAD)
            actors,vehicle=base.Models(main['protocol']),VehicleConfig(**main['vehicle'])
            torch.manual_seed(20261125)
            zero=initialize_fused(groups,old_head).eval()
            assert preference.metrics(zero,groups)['switches']==0
            identity=output/'identity'
            identity.mkdir()
            entry=main['old_parents'][0]
            key=f"parent-{entry['index']}-zero"
            with storage.exploration_lock(identity):
                store=storage.ExplorationStore(identity,verify,budget)
                row,_=store.execute(key,lambda _:runtime.execute(entry,actors,vehicle,budget,zero))
                original,_=storage.verify_unit(banks[0]/'B/units'/f"parent-{entry['index']}-baseline")
                stages.compare_identity(row,original)
            audit_units(output,identity,budget,verify,[dict(key=key,entry=entry)],
                lambda item,value:runtime.audit(item['entry'],value,actors,vehicle,budget,zero),preflight=False)
            unit=base.read(identity/'units'/key/'completed.json')
            folds=[]
            for fold in range(4):
                training=[g for g in groups if assignment[g['parent_id']]!=fold]
                validation=[g for g in groups if assignment[g['parent_id']]==fold]
                assert len({g['parent_id'] for g in training})==72 and len({g['parent_id'] for g in validation})==24
                started=time.perf_counter()
                model,training_report=train(training,old_head,budget)
                seconds=time.perf_counter()-started
                path=output/f'fold-{fold}.pt'
                save_model(path,model,training)
                weights,counts=training_weights(training)
                assert counts==training_report['class_counts']
                score=CorrectedPreference(reload_model(path),weights).eval()
                metrics=preference.metrics(score,validation)
                folds.append(dict(fold=fold,training=training_report,metrics=metrics,class_weights=weights.tolist(),
                    checkpoint_sha256=base.digest(path),training_seconds=seconds))
                write(output/'cv-progress.json',dict(completed_folds=len(folds),folds=4))
                print(f"FUSION CV {fold}: {metrics['arrived']}/{metrics['collision']}",flush=True)
                verify()
                if fold==0:
                    estimate=budget.elapsed()+seconds*4*1.5+unit['elapsed_seconds']/row['steps']*600*64*1.5+180
                    write(output/'preflight.json',dict(expected_total_seconds=estimate,limit_seconds=limit,
                        measured_zero_steps=row['steps'],measured_zero_seconds=unit['elapsed_seconds'],
                        control_units=32,full_replays=32))
                    if estimate>=limit:
                        write(output/'report.json',dict(status='needs_run_plan',reason='preflight_time_estimate',
                            stage_breakthrough=False,candidate_adopted=False))
                        return
            cv=stages.aggregate([f['metrics'] for f in folds])
            baseline=inputs.old.selection_metrics(None,groups)
            additive=base.read(secondary/'selection.json')['corrected_cv']
            eligible=development_eligible(cv,baseline,additive)
            candidate=None
            if eligible:
                model,training_report=train(groups,old_head,budget)
                candidate=output/'candidate.pt'
                save_model(candidate,model,groups)
                weights,_=training_weights(groups)
                score=CorrectedPreference(reload_model(candidate),weights).eval()
            write(output/'selection.json',dict(eligible=eligible,cv=cv,baseline=baseline,corrected_additive=additive,
                folds=folds,unique_candidate='fused48_corrected_200',parameter_count=sum(p.numel() for p in zero.parameters()),
                candidate_sha256=base.digest(candidate) if candidate else None,
                class_weights=weights.tolist() if candidate else None))
            confirmation=None
            if eligible:
                runtime_bindings.update({str(p.resolve()):base.digest(p) for p in (candidate,output/'selection.json')})
                write(output/'runtime-bindings.json',runtime_bindings)
                with patch.object(stages,'execution',runtime):
                    confirmation=stages.evaluate(banks[0],output,plan,entries,score,actors,vehicle,budget,verify,'fresh-normal')
            verify()
            assert all(base.digest(n)==sha for n,sha in hashes.items())
            write(output/'report.json',dict(status='completed',cv_eligible=eligible,confirmation=confirmation,
                stage_breakthrough=stage_breakthrough(confirmation) if confirmation else False,
                candidate_adopted=False,formal_overall_target_proven=False,trajectory_weights_updated=False,
                additional_combined_seconds=secondary_seconds+diagnostic_seconds+budget.elapsed(),
                total_activity_upper_bound=primary_seconds+secondary_seconds+diagnostic_seconds+probability_seconds+budget.elapsed()))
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
    parser.add_argument('--output',type=Path,default=Path('runs/verification/preference-nonlinear-fusion-20261125-v2'))
    args=parser.parse_args()
    if args.mode=='prepare':prepare(args.primary,args.output)
    else:run(args.primary,args.secondary,args.diagnostic,args.output)
