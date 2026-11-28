"""Bounded target ablation, fit-only selection, then gated normal closed-loop tests."""
from __future__ import annotations
import time
PROCESS_STARTED = time.perf_counter()

import argparse
from pathlib import Path
import shutil

import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import rolling_score_execution as execution
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.neural_exploration_common import audit_units
from sim import VehicleConfig
from training import rolling_score_fit as fitting


LIMIT = 2400


def freeze_plan(source, output, prior=None):
    parent = base.read(source/'plan.json')
    assert base.read(source/'completion.json')['status'] == 'audited'
    hashes = dict(parent['hashes'])
    files = [source/name for name in ('plan.json','completion.json','acceptance-review.json',
        'B/bank.json','B/independent-review.json')]
    files += [Path(__file__),Path('training/rolling_score_fit.py'),Path('experiments/rolling_score_execution.py'),
        Path('experiments/shared_selection_confidence.py'),Path('scripts/run_rolling_score_study.ps1')]
    if prior:
        previous = base.read(prior/'plan.json')
        assert previous['source']==str(source.resolve())
        assert base.read(prior/'error.json')['error']=='preflight estimate exceeds this bounded study; prepare a separate run plan'
        assert not (prior/'fit').exists(), 'prior training cannot be silently repeated'
        changed_drivers = {str(Path(__file__).resolve()),str(Path('scripts/run_rolling_score_study.ps1').resolve())}
        assert all(n in changed_drivers or base.digest(n)==sha for n,sha in previous['hashes'].items())
        files += [prior/name for name in ('plan.json','preflight.json','execution.json','error.json','identity/independent-review.json')]
        for key in ('units','audit/units'):
            files += list((prior/'identity'/key).glob('*/completed.json'))
    for record in base.read(source/'B/independent-review.json')['units']:
        files.append(source/'B/units'/record['key']/'completed.json')
    hashes.update({str(p.resolve()):base.digest(p) for p in files})
    assert all(base.digest(name)==sha for name,sha in hashes.items()), 'source identity drift'
    contract = Path('spec/shared_rolling_score.md')
    for name in [*hashes,str(contract.resolve())]:
        path = Path(name)
        if path.suffix in ('.py','.ps1','.md'):
            snapshot = output/'source-snapshot'/path.resolve().relative_to(Path.cwd())
            snapshot.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,snapshot)
    plan = dict(schema='rolling-score-study-v1',source=str(source.resolve()),hashes=hashes,
        contract_sha256=base.digest(contract),arms=list(fitting.ARMS),seed=20261124,updates=200,
        seconds=LIMIT,trigger=.65,gap=.35,B_parents=parent['B_parents'],B_independent=parent['B_independent'],
        protocol=parent['protocol'],vehicle=parent['vehicle'],automatic_adoption=False,S9_read=False,
        prior_preflight=str(prior.resolve()) if prior else None,
        carried_seconds=base.read(prior/'execution.json')['active_elapsed_seconds'] if prior else 0.)
    write(output/'plan.json',plan)
    identities = {n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns) for n in hashes}
    def verify():
        if any((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)!=stamp for n,stamp in identities.items()):
            raise ValueError('input changed during study')
    return plan,verify


def zero_update_preflight(source, output, plan, groups, models, vehicle, budget, verify):
    fit_groups = [g for g in groups if g['partition']=='fit']
    old_head = base.old.short.load_head(base.old.full.HEAD)
    score = fitting.initialize_score('context_full',fit_groups,old_head).eval()
    assert all(fitting.choose_candidate(score,g['frame'],g['context'])==g['frame']['selected'] for g in groups)
    directory = output/'identity'
    directory.mkdir(exist_ok=True)
    entry = plan['B_parents'][0]
    item = dict(key=f"parent-{entry['index']}-zero",entry=entry)
    with storage.exploration_lock(directory):
        store = storage.ExplorationStore(directory,verify,budget)
        row,_ = store.execute(item['key'],lambda _:execution.execute(entry,models,vehicle,budget,score))
        golden,_ = storage.verify_unit(source/'B/units'/f"parent-{entry['index']}-baseline")
        execution.compare_identity(row,golden)
        for step,cache in golden['input_cache'].items():
            decision = next(d for d in row['decisions'] if d['step']==step)
            assert decision['context_sha256'] == base.trajectory_digest(cache['student_context'])
    audit_units(output,directory,budget,verify,[item],
        lambda i,r:execution.audit(i['entry'],r,models,vehicle,budget,score),preflight=False)
    manifest = base.read(directory/'units'/item['key']/'completed.json')
    baselines = base.read(source/'acceptance-review.json')['baselines']
    total_steps = sum(r['steps'] for r in baselines)
    seconds_per_step = manifest['elapsed_seconds']/max(1,row['steps'])
    # Budget all optional stages together, including all-new 600-step trajectories as a sensitivity bound.
    estimate = budget.elapsed() + seconds_per_step*(2*total_steps + 16*total_steps/40)*2 + 120
    conservative = budget.elapsed() + seconds_per_step*600*96*1.5 + 120
    report = dict(status='verified',steps=row['steps'],single_episode_seconds=manifest['elapsed_seconds'],
        estimated_total_seconds=estimate,conservative_all_600_seconds=conservative,baseline_total_steps=total_steps,
        limit_seconds=LIMIT,offline_identity_queries=len(groups),
        current_context_and_native_reference_verified=True)
    write(output/'preflight.json',report)
    if estimate > LIMIT or conservative >= 3600:
        raise TimeoutError('preflight estimate exceeds this bounded study; prepare a separate run plan')
    return old_head


def fit_and_screen(source,output,groups,old_head,budget):
    fit = [g for g in groups if g['partition']=='fit']
    held = [g for g in groups if g['partition']=='holdout']
    directory = output/'fit'
    directory.mkdir()
    scores, reports = {}, {}
    original_fit = fitting.selection_metrics(None,fit)
    for arm in fitting.ARMS:
        score,report = fitting.train_score(arm,fit,old_head,budget)
        path = directory/f'{arm}.pt'
        fitting.save_score(path,score,source)
        reloaded = fitting.load_score(path)
        metrics = fitting.selection_metrics(reloaded,fit)
        report.update(metrics=metrics,eligible=fitting.screen_passed(metrics,original_fit),checkpoint_sha256=base.digest(path))
        scores[arm],reports[arm] = reloaded,report
        print(f"FIT {arm} arrived={metrics['arrived']} collision={metrics['collision']} introduced={metrics['introduced']}",flush=True)
    eligible = [a for a in fitting.ARMS if reports[a]['eligible']]
    chosen = min(eligible,key=lambda a:(reports[a]['metrics']['collision'],-reports[a]['metrics']['arrived'],fitting.ARMS.index(a))) if eligible else None
    selection = dict(chosen=chosen,selected_using='fit_only_fixed_epoch_and_thresholds',original_fit=original_fit,
        reports=reports,candidate_sha256=reports[chosen]['checkpoint_sha256'] if chosen else None)
    write(output/'selection.json',selection)
    # All held-out diagnostics happen only after the unique choice has been persisted.
    original_held = fitting.selection_metrics(None,held)
    held_metrics = {a:fitting.selection_metrics(s,held) for a,s in scores.items()}
    passed = chosen is not None and fitting.screen_passed(held_metrics[chosen],original_held)
    write(output/'offline-review.json',dict(status='passed' if passed else 'quality_rejected',
        chosen=chosen,selection_sha256=base.digest(output/'selection.json'),original=original_held,
        arms=held_metrics,runner_up_not_promoted=True))
    return scores.get(chosen),passed


def summarize_row(row,entry,arm):
    return dict(parent_id=row['parent_id'],scene=row['scene'],partition=entry['partition'],arm=arm,
        success=row['success'],collision=row['collision'],steps=row['steps'])


def evaluate_stage(source,output,entries,models,vehicle,budget,verify,score,stage):
    directory = output/stage
    directory.mkdir()
    items,rows,baseline_sources = [],[],{}
    with storage.exploration_lock(directory):
        store = storage.ExplorationStore(directory,verify,budget)
        for entry in entries:
            if stage=='closure':
                unit = source/'B/units'/f"parent-{entry['index']}-baseline"
                old,_ = storage.verify_unit(unit)
                baseline_sources[entry['metadata']['task_id']] = dict(path=str(unit.resolve()),completed_sha256=base.digest(unit/'completed.json'))
                rows.append(summarize_row(old,entry,'old'))
            for arm in (('new',) if stage=='closure' else ('old','new')):
                key = f"parent-{entry['index']}-{arm}"
                def operation(_,entry=entry,arm=arm):
                    return (execution.execute(entry,models,vehicle,budget,score) if arm=='new'
                        else base.execute_episode(entry,'B',0,models,vehicle,budget,600))
                row,_ = store.execute(key,operation)
                rows.append(summarize_row(row,entry,arm))
                items.append(dict(key=key,entry=entry,arm=arm))
            write(directory/'progress.json',dict(completed_parents=len({r['parent_id'] for r in rows}),parents=len(entries),new_units=len(items)))
    def audit(item,row):
        if item['arm']=='new':
            execution.audit(item['entry'],row,models,vehicle,budget,score)
        else:
            from experiments.shared_selection_calibration import check_static_trace
            check_static_trace(item['entry'],row,vehicle)
            replay = base.execute_episode(item['entry'],'B',0,models,vehicle,budget,600)
            from experiments.neural_exploration_common import compare_execution
            compare_execution(row,replay,('decisions','success','collision','steps'))
    audit_units(output,directory,budget,verify,items,audit,preflight=False)
    overall = execution.closed_loop_metrics(rows)
    held = execution.closed_loop_metrics([r for r in rows if r['partition']=='holdout'])
    passed = overall['passed'] and held['passed']
    report = dict(status='passed' if passed else 'quality_rejected',rows=rows,overall=overall,holdout=held,
        baseline_reused_from_audited_bank=baseline_sources,new_units=len(items),full_replays=len(items))
    write(directory/'report.json',report)
    return report


def run(source,output,prior=None):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json = write
    base.old.atomic_write_json = write
    with scheduler_lock():
        output.mkdir(parents=True,exist_ok=False)
        carried = base.read(prior/'execution.json')['active_elapsed_seconds'] if prior else 0.
        budget = base.old.RunBudget(output,LIMIT,used=carried+time.perf_counter()-PROCESS_STARTED)
        try:
            plan,verify = freeze_plan(source,output,prior)
            if prior:
                shutil.copytree(prior/'identity',output/'identity')
            groups = fitting.load_groups(source,budget)
            models,vehicle = base.Models(plan['protocol']),VehicleConfig(**plan['vehicle'])
            frozen = base.digest(base.POLICY)
            old_head = zero_update_preflight(source,output,plan,groups,models,vehicle,budget,verify)
            score,passed = fit_and_screen(source,output,groups,old_head,budget)
            closure,independent = None,None
            if passed:
                closure = evaluate_stage(source,output,plan['B_parents'],models,vehicle,budget,verify,score,'closure')
                if closure['status']=='passed':
                    independent = evaluate_stage(source,output,plan['B_independent'],models,vehicle,budget,verify,score,'independent')
            verify()
            assert base.digest(base.POLICY)==frozen
            assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
            assert base.digest(output/'source-snapshot/spec/shared_rolling_score.md')==plan['contract_sha256']
            write(output/'report.json',dict(status='completed',offline_passed=passed,closure=closure,independent=independent,
                training_started=True,trajectory_weights_updated=False,candidate_adopted=False,S9_read=False,
                active_elapsed_seconds=budget.elapsed(),plan_sha256=base.digest(output/'plan.json')))
        except BaseException as exc:
            write(output/'error.json',dict(type=type(exc).__name__,error=str(exc)))
            raise
        finally:
            budget.save()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('runs/verification/shared-selection-expanded-20261124'))
    parser.add_argument('--output',type=Path,default=Path('runs/verification/shared-rolling-score-20261124'))
    parser.add_argument('--prior-preflight',type=Path)
    args = parser.parse_args()
    run(args.source,args.output,args.prior_preflight)
