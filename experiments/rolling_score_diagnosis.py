"""Diagnose a rejected fixed scorer without further holdout tuning or deployment."""
from __future__ import annotations
import time
PROCESS_STARTED = time.perf_counter()

import argparse
import hashlib
from pathlib import Path
import shutil

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from training import rolling_score_fit as fitting


def parent_folds(groups):
    if any(g['partition']!='fit' for g in groups):
        raise ValueError('cross-validation cannot include holdout parents')
    scenes = {}
    for parent in sorted({g['parent_id'] for g in groups}):
        scenes.setdefault(parent.split('-')[0],[]).append(parent)
    if len(scenes)!=2 or any(len(parents)!=16 for parents in scenes.values()):
        raise ValueError('expected 16 fit parents per scene')
    assignment = {}
    for parents in scenes.values():
        ordered = sorted(parents,key=lambda p:hashlib.sha256(('rolling-score-cv-v1|'+p).encode()).hexdigest())
        assignment.update({parent:index%4 for index,parent in enumerate(ordered)})
    return assignment


def explain_fixed_score(score,groups):
    explanations = []
    for group in groups:
        frame = group['frame']
        outcomes = {o['head']:o for o in group['outcomes']}
        old = outcomes[frame['selected']]
        chosen = fitting.choose_candidate(score,frame,group['context'])
        recoverable = not old['success'] and any(o['success'] for o in outcomes.values())
        introduced = not old['collision'] and outcomes[chosen]['collision']
        if not recoverable and not introduced:
            continue
        features = np.asarray(frame['features'],np.float32)
        risks = score.risks(group['context'],frame['names'],features)
        best = int(np.argmin(risks))
        if outcomes[chosen]['success']:
            reason = 'recovered'
        elif not outcomes[frame['names'][best]]['success']:
            reason = 'lowest_predicted_risk_candidate_also_fails'
        elif risks[0] < .65:
            reason = 'primary_below_trigger'
        elif frame['names'][best]=='previous' and chosen!='position':
            reason = 'previous_only_compared_when_primary_retained'
        elif features[best,9] < max(.08,.3*features[0,9]):
            reason = 'movement_eligibility'
        elif risks[best] > risks[0]-.35:
            reason = 'risk_gap'
        else:
            reason = 'selection_order_or_other_constraint'
        explanations.append(dict(parent_id=group['parent_id'],step=frame['step'],partition=group['partition'],
            original=frame['selected'],chosen=chosen,recoverable=recoverable,introduced_collision=introduced,reason=reason,
            candidates=[dict(head=name,risk=float(risks[i]),movement=float(features[i,9]),
                success=outcomes[name]['success'],collision=outcomes[name]['collision']) for i,name in enumerate(frame['names'])]))
    return explanations


def aggregate_metrics(metrics):
    keys = ('queries','arrived','collision','recovered','introduced','switches')
    return dict({key:sum(m[key] for m in metrics) for key in keys},
        recovered_parent_ids=sorted({p for m in metrics for p in m['recovered_parent_ids']}),
        introduced_parent_ids=sorted({p for m in metrics for p in m['introduced_parent_ids']}))


def run(study):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with scheduler_lock():
        original = base.read(study/'report.json')
        assert original['status']=='completed' and not original['offline_passed']
        plan = base.read(study/'plan.json')
        assert all(base.digest(name)==sha for name,sha in plan['hashes'].items())
        assert original['plan_sha256']==base.digest(study/'plan.json')
        output = study/'diagnosis'
        output.mkdir(exist_ok=False)
        carried = base.read(study/'execution.json')['active_elapsed_seconds']
        budget = base.old.RunBudget(output,2400,used=carried+time.perf_counter()-PROCESS_STARTED)
        source = Path(plan['source'])
        bindings = {str(Path(__file__).resolve()):base.digest(__file__),
            str((study/'plan.json').resolve()):base.digest(study/'plan.json'),
            str((study/'execution.json').resolve()):base.digest(study/'execution.json'),
            str((study/'selection.json').resolve()):base.digest(study/'selection.json'),
            str((study/'offline-review.json').resolve()):base.digest(study/'offline-review.json')}
        for arm in fitting.ARMS:
            path = study/'fit'/f'{arm}.pt'
            bindings[str(path.resolve())] = base.digest(path)
        contract = Path('spec/shared_rolling_score.md')
        shutil.copyfile(contract,output/'contract-snapshot.md')
        write(output/'plan.json',dict(schema='rolling-score-diagnosis-v1',bindings=bindings,carried_seconds=carried,
            seconds=2400,cv_parent_partition='fit_only',folds=4,models_not_promoted=True,
            contract_sha256=base.digest(contract)))
        try:
            groups = fitting.load_groups(source,budget)
            fit = [g for g in groups if g['partition']=='fit']
            held = [g for g in groups if g['partition']=='holdout']
            assignment = parent_folds(fit)
            write(output/'parent-folds.json',assignment)
            selected = base.read(study/'selection.json')['chosen']
            score = fitting.load_score(study/'fit'/f'{selected}.pt')
            explanations = explain_fixed_score(score,held)
            old_head = base.old.short.load_head(base.old.full.HEAD)
            folds = []
            for fold in range(4):
                training = [g for g in fit if assignment[g['parent_id']]!=fold]
                validation = [g for g in fit if assignment[g['parent_id']]==fold]
                train_ids = {g['parent_id'] for g in training}
                val_ids = {g['parent_id'] for g in validation}
                assert len(train_ids)==24 and len(val_ids)==8 and not train_ids & val_ids
                reports = {}
                for arm in fitting.ARMS:
                    score,training_report = fitting.train_score(arm,training,old_head,budget)
                    path = output/f'fold-{fold}-{arm}.pt'
                    fitting.save_score(path,score,source)
                    reports[arm] = dict(validation=fitting.selection_metrics(score,validation),
                        checkpoint_sha256=base.digest(path),training=training_report)
                folds.append(dict(fold=fold,train_parent_ids=sorted(train_ids),validation_parent_ids=sorted(val_ids),
                    baseline=fitting.selection_metrics(None,validation),arms=reports))
                write(output/'progress.json',dict(completed_folds=len(folds),folds=4))
                print(f'CV FOLD {fold} completed',flush=True)
            assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
            assert all(base.digest(n)==sha for n,sha in bindings.items())
            report = dict(status='verified_diagnostic',baseline=aggregate_metrics([f['baseline'] for f in folds]),
                arms={a:aggregate_metrics([f['arms'][a]['validation'] for f in folds]) for a in fitting.ARMS},
                folds=folds,fixed_model_holdout_explanations=explanations,selection_tuning=False,
                normal_closure_started=False,independent_parents_consumed=False,candidate_adopted=False,
                source_used_seconds=carried,active_elapsed_seconds=budget.elapsed())
            write(output/'report.json',report)
        finally:
            budget.save()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=Path('runs/verification/shared-rolling-score-v2-20261124'))
    run(parser.parse_args().study)
