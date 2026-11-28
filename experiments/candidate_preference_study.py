"""Fixed reference-relative hypothesis; only fit-domain development selects a model."""
from __future__ import annotations
import time
PROCESS_STARTED = time.perf_counter()

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import candidate_sequence_study as prior_study
from experiments import candidate_preference_execution as execution
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.neural_exploration_common import audit_units
from experiments.rolling_score_execution import compare_identity
from sim import VehicleConfig
from training import candidate_sequence_fit as fitting
from training import candidate_preference as preference


def run(prior,output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json=write
    base.old.atomic_write_json=write
    with scheduler_lock():
        parent = base.read(prior/'plan.json')
        assert base.read(prior/'report.json')['cv_status']=='quality_rejected'
        assert all(base.digest(n)==sha for n,sha in parent['hashes'].items())
        output.mkdir(exist_ok=False)
        source = Path(parent['source'])
        carried = base.read(prior/'execution.json')['active_elapsed_seconds']
        budget = base.old.RunBudget(output,2400,used=carried+time.perf_counter()-PROCESS_STARTED)
        paths = [Path(__file__),Path('training/candidate_preference.py'),Path('experiments/candidate_preference_execution.py'),
            prior/'plan.json',prior/'execution.json',prior/'report.json',prior/'parent-folds.json']
        hashes = dict(parent['hashes'])
        hashes.update({str(p.resolve()):base.digest(p) for p in paths})
        spec = Path('spec/candidate_sequence_score.md')
        shutil.copyfile(spec,output/'contract-snapshot.md')
        plan = dict(parent,schema='candidate-preference-study-v1',hashes=hashes,contract_sha256=base.digest(spec),
            carried_seconds=carried,prior=str(prior.resolve()),gain_min=.55,harm_max=.15,updates=200)
        write(output/'plan.json',plan)
        stamps={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns) for n in hashes}
        def verify():
            if any((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)!=s for n,s in stamps.items()):raise ValueError('input drift')
        try:
            groups = fitting.load_fit_groups(source,budget)
            assignment = base.read(prior/'parent-folds.json')
            old_head = base.old.short.load_head(base.old.full.HEAD)
            folds=[]
            for fold in range(4):
                training=[g for g in groups if assignment[g['parent_id']]!=fold]
                validation=[g for g in groups if assignment[g['parent_id']]==fold]
                train_ids,val_ids={g['parent_id'] for g in training},{g['parent_id'] for g in validation}
                assert len(train_ids)==24 and len(val_ids)==8 and not train_ids&val_ids
                model,training_report=preference.train(training,old_head,budget)
                path=output/f'fold-{fold}.pt'
                torch.save(dict(schema='candidate-preference-v1',state=model.state_dict(),
                    trajectory_sha256=base.digest(base.POLICY),source_bank_sha256=base.digest(source/'B/bank.json')),path)
                metrics=preference.metrics(model,validation)
                folds.append(dict(fold=fold,train_parent_ids=sorted(train_ids),validation_parent_ids=sorted(val_ids),
                    training=training_report,metrics=metrics,checkpoint_sha256=base.digest(path)))
                print(f"PREFERENCE FOLD {fold}: {metrics['arrived']}/{metrics['collision']} new_hits={metrics['introduced']}",flush=True)
            metrics=prior_study.aggregate([f['metrics'] for f in folds])
            baseline=fitting.old.selection_metrics(None,groups)
            passed=(metrics['arrived']>=baseline['arrived']+4 and not metrics['introduced_parent_ids']
                and len(metrics['recovered_parent_ids'])>=2 and all(v['arrived']>=v['old_arrived'] and v['collision']<=v['old_collision'] for v in metrics['scenes'].values()))
            write(output/'selection.json',dict(status='development_passed' if passed else 'quality_rejected',
                metrics=metrics,baseline=baseline,folds=folds,independent_validation=False))
            closure,independent=None,None
            if passed:
                models,vehicle=base.Models(plan['protocol']),VehicleConfig(**plan['vehicle'])
                zero=preference.initialize(groups,old_head).eval()
                identity=output/'identity'
                identity.mkdir()
                entry=plan['B_parents'][0]
                key=f"parent-{entry['index']}-zero"
                with storage.exploration_lock(identity):
                    store=storage.ExplorationStore(identity,verify,budget)
                    row,_=store.execute(key,lambda _:execution.execute(entry,models,vehicle,budget,zero))
                    original,_=storage.verify_unit(source/'B/units'/f"parent-{entry['index']}-baseline")
                    compare_identity(row,original)
                audit_units(output,identity,budget,verify,[dict(key=key,entry=entry)],
                    lambda i,r:execution.audit(i['entry'],r,models,vehicle,budget,zero),preflight=False)
                unit=base.read(identity/'units'/key/'completed.json')
                total_steps=sum(r['steps'] for r in base.read(source/'acceptance-review.json')['baselines'])
                per_step=unit['elapsed_seconds']/row['steps']
                expected=budget.elapsed()+per_step*(2*total_steps+16*total_steps/40)*2+120
                conservative=budget.elapsed()+per_step*600*96*1.5+120
                write(output/'preflight.json',dict(expected_total_seconds=expected,conservative_total_seconds=conservative,limit_seconds=2400))
                if expected>2400 or conservative>=3600:
                    write(output/'report.json',dict(status='needs_run_plan',development_passed=True,
                        expected_total_seconds=expected,conservative_total_seconds=conservative,candidate_adopted=False))
                    return
                model,training_report=preference.train(groups,old_head,budget)
                torch.save(dict(schema='candidate-preference-v1',state=model.state_dict()),output/'candidate.pt')
                write(output/'full-fit.json',training_report)
                with patch.object(prior_study,'execution',execution):
                    closure=prior_study.evaluate(source,output,plan,plan['B_parents'],model,models,vehicle,budget,verify,'closure')
                    if closure['status']=='passed':
                        independent=prior_study.evaluate(source,output,plan,plan['B_independent'],model,models,vehicle,budget,verify,'independent')
            verify()
            assert all(base.digest(n)==sha for n,sha in hashes.items())
            assert base.digest(output/'contract-snapshot.md')==plan['contract_sha256']
            write(output/'report.json',dict(status='completed',development_passed=passed,metrics=metrics,
                closure=closure,independent=independent,candidate_adopted=False,trajectory_weights_updated=False,
                active_elapsed_seconds=budget.elapsed(),source_used_seconds=carried,plan_sha256=base.digest(output/'plan.json')))
        except BaseException as exc:
            write(output/'error.json',dict(type=type(exc).__name__,error=str(exc)))
            raise
        finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,default=Path('runs/verification/candidate-sequence-exploration-20261125'))
    parser.add_argument('--output',type=Path,default=Path('runs/verification/candidate-preference-exploration-20261125'))
    args=parser.parse_args()
    run(args.prior,args.output)
