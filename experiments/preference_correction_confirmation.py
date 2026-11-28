"""Prospectively registered, separate post-run confirmation; primary pipeline stays frozen."""
from __future__ import annotations
import time
PROCESS_STARTED=time.perf_counter()

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.neural_exploration_common import audit_units
from experiments import candidate_sequence_study as stages
from experiments import candidate_preference_execution as runtime
from experiments.candidate_score_growth_learning import load_partition
from experiments.rolling_score_execution import closed_loop_metrics
from experiments.preference_probability_audit import CorrectedPreference
from training import candidate_preference as preference
from training import candidate_sequence_fit as inputs
from sim import VehicleConfig


def training_weights(groups):
    _,_,labels,weights=preference.pair_indices(groups)
    frequencies=torch.stack([weights[labels==c].sum() for c in range(3)])
    if not bool((frequencies>0).all()):raise ValueError('missing training class')
    return frequencies.sum()/(3*frequencies),torch.bincount(labels,minlength=3).tolist()


def restore_model(path):
    record=torch.load(path,map_location='cpu',weights_only=True)
    assert record['trajectory_sha256']==base.digest(base.POLICY)
    model=preference.CandidatePreference(record['state']['candidate.center'],record['state']['candidate.scale'])
    model.load_state_dict(record['state'])
    return model.eval(),record


def eligible_cv(metrics,baseline):
    return (metrics['arrived']>=baseline['arrived']+8 and not metrics['introduced_parent_ids']
        and len(metrics['recovered_parent_ids'])>=4 and all(v['arrived']>=v['old_arrived'] and v['collision']<=v['old_collision'] for v in metrics['scenes'].values()))


def pilot_breakthrough(confirmation,independent):
    if not confirmation or confirmation['status']!='passed' or not independent:return False
    metrics=independent['metrics']
    safe=(not metrics['introduced_collisions'] and len(metrics['gains'])>=len(metrics['losses'])
        and all(v['new']['success']>=v['old']['success'] and v['new']['collision']<=v['old']['collision'] for v in metrics['scenes'].values()))
    new_rows=[r for r in independent['rows'] if r['arm']=='new']
    independent_success=sum(r['success'] for r in new_rows)
    net=len(confirmation['metrics']['gains'])-len(confirmation['metrics']['losses'])+len(metrics['gains'])-len(metrics['losses'])
    return bool(safe and len(new_rows)==4 and independent_success==4
        and not any(r['collision'] for r in new_rows) and confirmation['new_success']>=15 and net>=4)


def normal_holdout(primary,output,entries,score,actors,vehicle,budget,verify):
    directory=output/'confirmation'
    directory.mkdir()
    rows,items=[],[]
    assert len(entries)==16
    with storage.exploration_lock(directory):
        store=storage.ExplorationStore(directory,verify,budget)
        for entry in entries:
            source=primary/f"shard-{entry['shard']}"
            old,_=storage.verify_unit(source/'B/units'/f"parent-{entry['index']}-baseline")
            key=f"parent-{entry['index']}-new"
            row,_=store.execute(key,lambda _,entry=entry:runtime.execute(entry,actors,vehicle,budget,score))
            for arm,value in (('old',old),('new',row)):
                rows.append(dict(parent_id=value['parent_id'],scene=value['scene'],arm=arm,success=value['success'],collision=value['collision']))
            items.append(dict(key=key,entry=entry))
            write(directory/'progress.json',dict(completed_parents=len(items),parents=16))
    audit_units(output,directory,budget,verify,items,
        lambda item,row:runtime.audit(item['entry'],row,actors,vehicle,budget,score),preflight=False)
    metrics=closed_loop_metrics(rows)
    new_success=sum(r['success'] for r in rows if r['arm']=='new')
    passed=metrics['passed'] and len(metrics['gains'])-len(metrics['losses'])>=2 and new_success>=15
    report=dict(status='passed' if passed else 'quality_rejected',rows=rows,metrics=metrics,new_success=new_success,
        new_units=16,full_replays=16)
    write(directory/'report.json',report)
    return report


def run(primary,output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    registration=base.read(output/'registration.json')
    assert not registration['new_holdout_units_present'] and not registration['main_learning_started']
    assert registration['main_plan_sha256']==base.digest(primary/'plan.json')
    assert base.digest(output/'contract-registration.md')==registration['contract_sha256']
    assert base.read(primary/'pipeline-report.json')['status']=='completed'
    assert not (output/'run-plan.json').exists(), 'no automatic repeats of this confirmation'
    main=base.read(primary/'plan.json')
    primary_seconds=base.read(primary/'execution.json')['active_elapsed_seconds']
    auxiliary=base.read(Path('runs/verification/preference-probability-audit-20261125/report.json'))['active_seconds']
    remaining=min(2400,32400-primary_seconds-auxiliary)
    if remaining<120:
        write(output/'report.json',dict(status='needs_run_plan',reason='remaining_cumulative_budget',stage_breakthrough=False))
        return
    budget=base.old.RunBudget(output,remaining,used=time.perf_counter()-PROCESS_STARTED)
    with scheduler_lock():
        banks=[Path(main['source']),primary/'shard-1',primary/'shard-2']
        hashes=dict(main['hashes'])
        paths=[Path(__file__),Path('experiments/preference_probability_audit.py'),primary/'plan.json',
            primary/'execution.json',primary/'pipeline-report.json',
            primary/'learning/selection.json',output/'registration.json',output/'contract-registration.md']
        paths += [primary/'learning'/f'size-{s}.pt' for s in (32,64,96)]
        paths += [primary/'learning'/f'cv-fold-{i}.pt' for i in range(4)]
        paths += [p/name for p in banks for name in ('B/bank.json','B/independent-review.json','completion.json')]
        hashes.update({str(p.resolve()):base.digest(p) for p in paths})
        assert all(base.digest(n)==sha for n,sha in hashes.items())
        spec=Path('spec/preference_correction_confirmation.md')
        shutil.copyfile(spec,output/'contract-execution.md')
        plan=dict(main,schema='preference-correction-confirmation-v1',hashes=hashes,source_primary=str(primary.resolve()),
            registration_sha256=base.digest(output/'registration.json'),contract_sha256=base.digest(spec),
            primary_active_seconds=primary_seconds,auxiliary_seconds=auxiliary,seconds=remaining)
        # audit_units expects plan.json; registration remains immutable and separate.
        write(output/'plan.json',plan)
        write(output/'run-plan.json',dict(plan_sha256=base.digest(output/'plan.json')))
        stamps={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns) for n in hashes}
        def verify():
            budget.check()
            assert all((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)==s for n,s in stamps.items())
        try:
            fits=[load_partition(p,'fit',budget) for p in banks]
            groups=fits[0]+fits[1]+fits[2]
            selected=base.read(primary/'learning/selection.json')
            raw_folds,corrected_folds=[],[]
            for fold in selected['cv_folds']:
                training=[g for g in groups if g['parent_id'] in fold['train_parent_ids']]
                validation=[g for g in groups if g['parent_id'] in fold['validation_parent_ids']]
                weights,counts=training_weights(training)
                assert counts==fold['training']['class_counts']
                model,_=restore_model(primary/'learning'/f"cv-fold-{fold['fold']}.pt")
                raw=preference.metrics(model,validation)
                assert raw==fold['metrics']
                corrected=preference.metrics(CorrectedPreference(model,weights).eval(),validation)
                raw_folds.append(raw)
                corrected_folds.append(corrected)
            corrected_cv=stages.aggregate(corrected_folds)
            cv_passed=eligible_cv(corrected_cv,selected['baseline'])
            sizes={32:fits[0],64:fits[0]+fits[1],96:groups}
            models,descriptions={},{}
            for size,training in sizes.items():
                model,record=restore_model(primary/'learning'/f'size-{size}.pt')
                assert set(record['fit_parent_ids'])=={g['parent_id'] for g in training}
                weights,counts=training_weights(training)
                models[size]=CorrectedPreference(model,weights).eval()
                descriptions[size]=dict(source_checkpoint_sha256=base.digest(primary/'learning'/f'size-{size}.pt'),
                    class_weights=weights.tolist(),class_counts=counts,fit_parent_ids=record['fit_parent_ids'])
            write(output/'selection.json',dict(candidate_size=96,cv_passed=cv_passed,corrected_cv=corrected_cv,
                baseline=selected['baseline'],raw_cv=selected['cv'],models=descriptions,registration_sha256=base.digest(output/'registration.json')))
            held=load_partition(banks[1],'holdout',budget)+load_partition(banks[2],'holdout',budget)
            assert len({g['parent_id'] for g in held})==16
            baseline=inputs.old.selection_metrics(None,held)
            curve={s:preference.metrics(m,held) for s,m in models.items()}
            passed=cv_passed and inputs.old.screen_passed(curve[96],baseline)
            write(output/'holdout-review.json',dict(status='passed' if passed else 'quality_rejected',baseline=baseline,
                learning_curve=curve,candidate_size=96,selection_sha256=base.digest(output/'selection.json'),secondary_comparison=True))
            confirmation,independent=None,None
            budget_safe=True
            if passed:
                first=base.read(primary/'preparation/identity/units/parent-1605-zero/completed.json')
                estimated=budget.elapsed()+first['elapsed_seconds']/182*600*48*1.5+180
                budget_safe=estimated<remaining
                write(output/'preflight.json',dict(expected_total_seconds=estimated,limit_seconds=remaining,
                    basis='48 executions/replays at 600 steps; measured identical runtime zero episode with factor1.5'))
                if budget_safe:
                    actors,vehicle=base.Models(main['protocol']),VehicleConfig(**main['vehicle'])
                    entries=[dict(e,shard=i) for i in (1,2) for e in base.read(primary/f'shard-{i}/plan.json')['B_parents'] if e['partition']=='holdout']
                    confirmation=normal_holdout(primary,output,entries,models[96],actors,vehicle,budget,verify)
                    if confirmation['status']=='passed' and not (primary/'independent').exists():
                        with patch.object(stages,'execution',runtime):
                            independent=stages.evaluate(Path(main['source']),output,plan,main['B_independent'],models[96],
                                actors,vehicle,budget,verify,'independent')
            breakthrough=pilot_breakthrough(confirmation,independent)
            verify()
            assert all(base.digest(n)==sha for n,sha in hashes.items())
            write(output/'report.json',dict(status='completed' if budget_safe else 'needs_run_plan',cv_passed=cv_passed,
                offline_passed=passed,confirmation=confirmation,independent=independent,stage_breakthrough=breakthrough,
                candidate_adopted=False,formal_overall_target_proven=False,primary_pipeline_changed=False,
                active_seconds=budget.elapsed(),total_activity_upper_bound=primary_seconds+auxiliary+budget.elapsed()))
        except BaseException as exc:
            write(output/'error.json',dict(type=type(exc).__name__,error=str(exc)))
            raise
        finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',type=Path,default=Path('runs/verification/candidate-score-growth-20261125'))
    parser.add_argument('--output',type=Path,default=Path('runs/verification/preference-correction-confirmation-20261125'))
    args=parser.parse_args()
    run(args.primary,args.output)
