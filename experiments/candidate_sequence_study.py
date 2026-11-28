"""Fixed development study, then gated full-rollout checks without holdout retuning."""
from __future__ import annotations
import time
PROCESS_STARTED = time.perf_counter()

import argparse
from pathlib import Path
import shutil

import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import candidate_sequence_execution as execution
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.neural_exploration_common import audit_units
from experiments.rolling_score_diagnosis import parent_folds,aggregate_metrics
from experiments.rolling_score_execution import compare_identity,closed_loop_metrics
from sim import VehicleConfig
from training import candidate_sequence_fit as fitting
from training import rolling_score_fit as old


def freeze(source,output):
    parent = base.read(source/'plan.json')
    hashes = dict(parent['hashes'])
    paths = [source/name for name in ('plan.json','completion.json','B/bank.json','B/independent-review.json','acceptance-review.json')]
    paths += [Path(n) for n in ('training/candidate_sequence_inputs.py','training/candidate_sequence_fit.py',
        'experiments/candidate_sequence_execution.py','experiments/candidate_sequence_study.py',
        'training/rolling_score_fit.py','experiments/rolling_score_diagnosis.py',
        'experiments/rolling_score_execution.py','experiments/shared_selection_confidence.py',
        'scripts/run_candidate_sequence_study.ps1')]
    paths += [source/'B/units'/r['key']/'completed.json' for r in base.read(source/'B/independent-review.json')['units']]
    hashes.update({str(p.resolve()):base.digest(p) for p in paths})
    assert all(base.digest(p)==sha for p,sha in hashes.items())
    spec = Path('spec/candidate_sequence_score.md')
    for name in [*hashes,str(spec.resolve())]:
        path = Path(name)
        if path.suffix in ('.py','.ps1','.md'):
            snapshot = output/'source-snapshot'/path.resolve().relative_to(Path.cwd())
            snapshot.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,snapshot)
    plan = dict(schema='candidate-sequence-study-v1',source=str(source.resolve()),hashes=hashes,
        contract_sha256=base.digest(spec),seconds=2400,seed=20261125,updates=200,
        arms=list(fitting.ARMS),B_parents=parent['B_parents'],B_independent=parent['B_independent'],
        vehicle=parent['vehicle'],protocol=parent['protocol'],trigger=.65,gap=.35,automatic_adoption=False)
    write(output/'plan.json',plan)
    stamps = {n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns) for n in hashes}
    def verify():
        if any((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)!=s for n,s in stamps.items()):
            raise ValueError('frozen input drift')
    return plan,verify


def aggregate(fold_metrics):
    totals = aggregate_metrics(fold_metrics)
    scenes = {}
    for metrics in fold_metrics:
        for scene,row in metrics['scenes'].items():
            target = scenes.setdefault(scene,{k:0 for k in row})
            for key,value in row.items():target[key]+=value
    totals['scenes'] = scenes
    return totals


def preflight(source,output,plan,groups,models,vehicle,budget,verify):
    identity = output/'identity'
    identity.mkdir()
    entry = plan['B_parents'][0]
    old_head = base.old.short.load_head(base.old.full.HEAD)
    score = fitting.initialize('bev_trajectory',groups,old_head).eval()
    assert fitting.metrics(score,groups)['switches']==0
    key = f"parent-{entry['index']}-zero"
    with storage.exploration_lock(identity):
        store = storage.ExplorationStore(identity,verify,budget)
        row,_ = store.execute(key,lambda _:execution.execute(entry,models,vehicle,budget,score))
        original,_ = storage.verify_unit(source/'B/units'/f"parent-{entry['index']}-baseline")
        compare_identity(row,original)
        for g in groups:
            if g['index']!=entry['index']:continue
            decision = next(d for d in row['decisions'] if d['step']==g['frame']['step'])
            assert decision['context_sha256']==base.trajectory_digest(g['context'])
            assert decision['bev_sha256']==g['frame']['bev_sha256']
            for call in decision['score_calls']:
                indices = [g['frame']['names'].index(n) for n in call['names']]
                assert call['sequence_sha256']==base.trajectory_digest(g['sequence'][indices].numpy())
    audit_units(output,identity,budget,verify,[dict(key=key,entry=entry)],
        lambda item,r:execution.audit(item['entry'],r,models,vehicle,budget,score),preflight=False)
    folds = parent_folds(groups)
    training = [g for g in groups if folds[g['parent_id']]!=0]
    timed,training_report = fitting.train('bev_joint',training,old_head,budget,updates=20)
    fitting.save_model(output/'timing-only.pt',timed,source)
    seconds = training_report['training_seconds']
    unit = base.read(identity/'units'/key/'completed.json')
    old_steps = sum(r['steps'] for r in base.read(source/'acceptance-review.json')['baselines'])
    seconds_per_step = unit['elapsed_seconds']/row['steps']
    estimate = budget.elapsed()+seconds/20*3400*2+seconds_per_step*(2*old_steps+16*old_steps/40)*2+120
    conservative = budget.elapsed()+seconds/20*3400*2+seconds_per_step*600*96*1.5+120
    report = dict(status='verified',timing_updates=20,training_seconds=seconds,
        identity_steps=row['steps'],expected_total_seconds=estimate,conservative_total_seconds=conservative,
        limit_seconds=2400,can_run_bounded=estimate<=2400 and conservative<3600)
    write(output/'preflight.json',report)
    return report,old_head,folds


def cross_validate(source,output,groups,old_head,folds,budget):
    directory = output/'cross-validation'
    directory.mkdir()
    reports = []
    for fold in range(4):
        training = [g for g in groups if folds[g['parent_id']]!=fold]
        validation = [g for g in groups if folds[g['parent_id']]==fold]
        train_ids,val_ids = {g['parent_id'] for g in training},{g['parent_id'] for g in validation}
        assert len(train_ids)==24 and len(val_ids)==8 and not train_ids&val_ids
        arms = {}
        for arm in fitting.ARMS:
            model,report = fitting.train(arm,training,old_head,budget)
            path = directory/f'fold-{fold}-{arm}.pt'
            fitting.save_model(path,model,source)
            reloaded = fitting.load_model(path)
            metrics = fitting.metrics(reloaded,validation)
            report.update(metrics=metrics,checkpoint_sha256=base.digest(path))
            arms[arm] = report
            print(f"FOLD {fold} {arm} {metrics['arrived']}/{metrics['collision']} new_hits={metrics['introduced']}",flush=True)
        reports.append(dict(fold=fold,train_parent_ids=sorted(train_ids),validation_parent_ids=sorted(val_ids),
            arms=arms,baseline=old.selection_metrics(None,validation)))
        write(directory/'progress.json',dict(completed_folds=len(reports),folds=4))
    totals = {arm:aggregate([r['arms'][arm]['metrics'] for r in reports]) for arm in fitting.ARMS}
    baseline = aggregate([r['baseline'] for r in reports])
    eligible = [a for a,m in totals.items() if m['arrived']>=baseline['arrived']+4 and not m['introduced_parent_ids']
        and len(m['recovered_parent_ids'])>=2 and all(s['arrived']>=s['old_arrived'] and s['collision']<=s['old_collision'] for s in m['scenes'].values())]
    selected = min(eligible,key=lambda a:(totals[a]['collision'],-totals[a]['arrived'],fitting.ARMS.index(a))) if eligible else None
    report = dict(status='development_passed' if selected else 'quality_rejected',folds=reports,arms=totals,
        baseline=baseline,selected=selected,independent_validation=False)
    write(output/'selection.json',dict(selected=selected,selected_using='fit_domain_cv_only',totals=totals,baseline=baseline))
    write(directory/'report.json',report)
    return selected,report


def evaluate(source,output,plan,entries,score,models,vehicle,budget,verify,stage):
    directory = output/stage
    directory.mkdir()
    rows,items = [],[]
    with storage.exploration_lock(directory):
        store = storage.ExplorationStore(directory,verify,budget)
        for entry in entries:
            if stage=='closure':
                row,_ = storage.verify_unit(source/'B/units'/f"parent-{entry['index']}-baseline")
                rows.append(dict(parent_id=row['parent_id'],scene=row['scene'],arm='old',success=row['success'],collision=row['collision']))
            for arm in (('new',) if stage=='closure' else ('old','new')):
                key = f"parent-{entry['index']}-{arm}"
                def operation(_,entry=entry,arm=arm):
                    return execution.execute(entry,models,vehicle,budget,score) if arm=='new' else base.execute_episode(entry,'B',0,models,vehicle,budget,600)
                row,_ = store.execute(key,operation)
                rows.append(dict(parent_id=row['parent_id'],scene=row['scene'],arm=arm,success=row['success'],collision=row['collision']))
                items.append(dict(key=key,entry=entry,arm=arm))
            write(directory/'progress.json',dict(parents=len(entries),completed_parents=len({r['parent_id'] for r in rows})))
    def audit(item,row):
        if item['arm']=='new':execution.audit(item['entry'],row,models,vehicle,budget,score)
        else:
            from experiments.shared_selection_calibration import check_static_trace
            from experiments.neural_exploration_common import compare_execution
            check_static_trace(item['entry'],row,vehicle)
            replay = base.execute_episode(item['entry'],'B',0,models,vehicle,budget,600)
            compare_execution(row,replay,('decisions','success','collision','steps'))
    audit_units(output,directory,budget,verify,items,audit,preflight=False)
    metrics = closed_loop_metrics(rows)
    passed = metrics['passed'] and (len(metrics['gains'])-len(metrics['losses'])>=2 if stage=='closure' else True)
    report = dict(status='passed' if passed else 'quality_rejected',rows=rows,metrics=metrics,new_units=len(items),full_replays=len(items),development_stage=stage=='closure')
    write(directory/'report.json',report)
    return report


def run(source,output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json = write
    base.old.atomic_write_json = write
    with scheduler_lock():
        output.mkdir(parents=True,exist_ok=False)
        budget = base.old.RunBudget(output,2400,used=time.perf_counter()-PROCESS_STARTED)
        try:
            plan,verify = freeze(source,output)
            groups = fitting.load_fit_groups(source,budget)
            write(output/'dataset-manifest.json',[dict(parent_id=g['parent_id'],step=g['frame']['step'],
                sequence_sha256=g['sequence_sha256'],input_manifest_sha256=g['input_manifest_sha256']) for g in groups])
            models,vehicle = base.Models(plan['protocol']),VehicleConfig(**plan['vehicle'])
            precheck,old_head,folds = preflight(source,output,plan,groups,models,vehicle,budget,verify)
            write(output/'parent-folds.json',folds)
            if not precheck['can_run_bounded']:
                write(output/'report.json',dict(status='needs_run_plan',preflight=precheck,training_started=False))
                return
            selected,cv = cross_validate(source,output,groups,old_head,folds,budget)
            closure,independent = None,None
            if selected:
                model,training_report = fitting.train(selected,groups,old_head,budget)
                fitting.save_model(output/'candidate.pt',model,source)
                write(output/'full-fit.json',training_report)
                closure = evaluate(source,output,plan,plan['B_parents'],model,models,vehicle,budget,verify,'closure')
                if closure['status']=='passed':
                    independent = evaluate(source,output,plan,plan['B_independent'],model,models,vehicle,budget,verify,'independent')
            verify()
            assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
            assert base.digest(output/'source-snapshot/spec/candidate_sequence_score.md')==plan['contract_sha256']
            write(output/'report.json',dict(status='completed',selected=selected,cv_status=cv['status'],closure=closure,
                independent=independent,candidate_adopted=False,trajectory_weights_updated=False,S9_read=False,
                plan_sha256=base.digest(output/'plan.json'),active_elapsed_seconds=budget.elapsed()))
        except BaseException as exc:
            write(output/'error.json',dict(type=type(exc).__name__,error=str(exc)))
            raise
        finally:budget.save()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('runs/verification/shared-selection-expanded-20261124'))
    parser.add_argument('--output',type=Path,default=Path('runs/verification/candidate-sequence-exploration-20261125'))
    args = parser.parse_args()
    run(args.source,args.output)
