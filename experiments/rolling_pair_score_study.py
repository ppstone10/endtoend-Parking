"""Development-only fixed-fold loss ablation after score ranking errors were diagnosed."""
from __future__ import annotations
import time
PROCESS_STARTED = time.perf_counter()

import argparse
from pathlib import Path
import shutil

import torch

from experiments import shared_planner_benefit as base
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.rolling_score_diagnosis import aggregate_metrics
from training import rolling_score_fit as fitting
from training.rolling_pair_score_fit import train_pair_score


def run(study):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with scheduler_lock():
        diagnosis = study/'diagnosis'
        previous = base.read(diagnosis/'report.json')
        assert previous['status']=='verified_diagnostic'
        plan = base.read(study/'plan.json')
        assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
        output = study/'pair-loss-development'
        output.mkdir(exist_ok=False)
        carried = base.read(diagnosis/'execution.json')['active_elapsed_seconds']
        budget = base.old.RunBudget(output,2400,used=carried+time.perf_counter()-PROCESS_STARTED)
        paths = [Path(__file__),Path('training/rolling_pair_score_fit.py'),diagnosis/'report.json',
            diagnosis/'execution.json',diagnosis/'parent-folds.json',study/'plan.json']
        bindings = {str(p.resolve()):base.digest(p) for p in paths}
        shutil.copyfile('spec/shared_rolling_score.md',output/'contract-snapshot.md')
        write(output/'plan.json',dict(schema='rolling-pair-loss-development-v1',bindings=bindings,carried_seconds=carried,
            seconds=2400,margin=.25,ranking_coefficient=.5,holdout_evaluation=False,candidate_adoption=False))
        try:
            source = Path(plan['source'])
            groups = fitting.load_groups(source,budget)
            fit = [g for g in groups if g['partition']=='fit']
            assignment = base.read(diagnosis/'parent-folds.json')
            assert len(assignment)==32
            old_head = base.old.short.load_head(base.old.full.HEAD)
            folds = []
            for fold in range(4):
                training = [g for g in fit if assignment[g['parent_id']]!=fold]
                validation = [g for g in fit if assignment[g['parent_id']]==fold]
                train_ids = {g['parent_id'] for g in training}
                val_ids = {g['parent_id'] for g in validation}
                assert len(train_ids)==24 and len(val_ids)==8 and not train_ids&val_ids
                score,training_report = train_pair_score(training,old_head,budget)
                path = output/f'fold-{fold}.pt'
                fitting.save_score(path,score,source)
                folds.append(dict(fold=fold,train_parent_ids=sorted(train_ids),validation_parent_ids=sorted(val_ids),
                    training=training_report,metrics=fitting.selection_metrics(score,validation),checkpoint_sha256=base.digest(path)))
                print(f'PAIR LOSS FOLD {fold} completed',flush=True)
            metrics = aggregate_metrics([f['metrics'] for f in folds])
            assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
            assert all(base.digest(n)==sha for n,sha in bindings.items())
            write(output/'report.json',dict(status='completed_development_only',baseline=previous['baseline'],
                full_bce_control=previous['arms']['context_full'],pair_loss=metrics,folds=folds,
                holdout_evaluated=False,independent_consumed=False,candidate_adopted=False,
                active_elapsed_seconds=budget.elapsed(),source_used_seconds=carried))
        finally:
            budget.save()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=Path('runs/verification/shared-rolling-score-v2-20261124'))
    run(parser.parse_args().study)
