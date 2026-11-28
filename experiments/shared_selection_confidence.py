"""重现既有风险拟合后仅在拟合父任务选择置信门槛，再单次留出/闭环验收。"""
from __future__ import annotations
import time
PROCESS_STARTED = time.perf_counter()

import argparse
from copy import deepcopy
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import shared_selection_calibration as calibration
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.neural_exploration_common import audit_units, compare_execution
from experiments.shared_planner_bank import read_training_tasks
from sim import VehicleConfig
from training.shared_planner_data import parent_partition


class ConfidenceSource(base.RecordedPortfolio):
    def __init__(self, *args, trigger, gap, **kwargs):
        super().__init__(*args, **kwargs)
        self.trigger, self.gap = trigger, gap

    def next_trajectory(self, state):
        self.budget.check()
        self.paths = None
        started = time.perf_counter_ns()
        with base.old.timed(self.samples, 'sensor_bev'):
            bev = self.sensor_pipeline.capture_bev(state.x, state.y, state.yaw)
        returns = base.old.short.occupied_in_world(bev, state)
        self.mpc.observe(returns, self.vehicle.length, self.vehicle.width, bev.resolution)
        with patch.object(self.mpc, 'nominal_preview', True):
            parent = self._predict(self.predictors[0], self.names[0], bev, state)
            primary = self._features(returns, self._preview(state, parent), parent)
            selected, arm = parent, 'position'
            if float(self._scores(primary[None])[0]) >= self.trigger:
                paths = [parent] + [self._predict(model, name, bev, state)
                    for name, model in zip(self.names[1:], self.predictors[1:], strict=True)]
                poses = [self._preview(state, path) for path in paths]
                features = np.stack([primary] + [self._features(returns, poses[i], path) for i, path in enumerate(paths[1:], 1)])
                chosen = base.old.select(features, self._scores(features), self.trigger, self.gap)
                selected, arm = paths[chosen], self.names[chosen]
                previous = self.mpc._progress_traj
                if chosen == 0 and not self.used_previous and previous is not None:
                    with base.old.timed(self.samples, 'previous_preview'):
                        poses = base.old.preview_retained(self.mpc, state)
                    retained = self._features(returns, poses, previous)
                    both = np.stack((primary, retained))
                    if base.old.select(both, self._scores(both), self.trigger, self.gap) == 1:
                        selected, arm = previous, 'previous'
        self.used_previous = arm == 'previous'
        self.counts[arm] += 1
        elapsed = (time.perf_counter_ns() - started) / 1e6
        self.call_ms.append(elapsed)
        self.decisions.append(dict(step=self.mpc.search_counts.get('solves', 0), selected=arm,
                                   global_sha256=base.trajectory_digest(selected.points)))
        return selected, elapsed


def choose(head, frame, trigger, gap):
    features = np.asarray(frame['features'], dtype=np.float32)
    risks = base.old.short.probabilities(*head, features)
    selected = base.old.select(features[:4], risks[:4], trigger, gap)
    if risks[0] >= trigger and selected == 0 and 'previous' in frame['names']:
        previous = frame['names'].index('previous')
        if base.old.select(features[[0, previous]], risks[[0, previous]], trigger, gap) == 1:
            selected = previous
    return frame['names'][selected]


def counts(head, groups, trigger, gap):
    result = dict(arrived=0, collision=0, recovered=0, introduced=0, switches=0)
    for group in groups:
        by_name = {r['head']: r for r in group['outcomes']}
        selected = choose(head, group['frame'], trigger, gap)
        old, new = by_name[group['frame']['selected']], by_name[selected]
        result['arrived'] += int(new['success'])
        result['collision'] += int(new['collision'])
        result['recovered'] += int(old['collision'] and new['success'])
        result['introduced'] += int(not old['collision'] and new['collision'])
        result['switches'] += int(selected != group['frame']['selected'])
    return result


def qualified(metrics, baseline):
    return (metrics['arrived'] >= baseline['arrived'] and metrics['collision'] <= baseline['collision']
            and metrics['introduced'] == 0 and metrics['recovered'] >= 1)


def reproduce(source, bank, output, budget):
    original = base.old.short.load_head(base.old.full.HEAD)
    net, center, scale = deepcopy(original)
    fit_groups = [g for g in bank['groups'] if g['partition'] == 'fit']
    held = [g for g in bank['groups'] if g['partition'] == 'holdout']
    examples = [(f, r['collision']) for g in fit_groups for f, r in zip(g['frame']['features'], g['outcomes'], strict=True)]
    x = torch.tensor([f for f, _ in examples], dtype=torch.float32)
    y = torch.tensor([label for _, label in examples], dtype=torch.float32)
    assert 0 < y.sum() < len(y)
    x = (x - center) / scale
    anchors = [p.detach().clone() for p in net.parameters()]
    optimizer = torch.optim.Adam(net.parameters(), lr=.005)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum()) / y.sum())
    old_history = base.read(source / 'fit-hidden/report.json')['history']
    history = []
    for update in range(1, 201):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(net(x).squeeze(-1), y) + .01 * sum((p - a).square().mean() for p, a in zip(net.parameters(), anchors, strict=True))
        loss.backward()
        optimizer.step()
        if update % 20 == 0:
            reference = old_history[update // 20 - 1]
            metrics = calibration.selection_counts((net.eval(), center, scale), held)
            assert abs(float(loss.detach()) - reference['loss']) <= 1e-6
            assert metrics == reference['metrics']
            history.append(dict(update=update, loss=float(loss.detach()), original_threshold_metrics=metrics))
    torch.save(dict(weights=net.state_dict(), center=center, scale=scale,
        data_sha256=base.digest(source / 'B/bank.json'), diagnostic_only=True), output / 'reproduced-ranker.pt')
    write(output / 'reproduction.json', dict(status='verified', history=history))
    return original, (net.eval(), center, scale), fit_groups, held


def execute(entry, models, vehicle, budget, head, trigger, gap):
    models.head = head
    def factory(*args, **kwargs): return ConfidenceSource(*args, trigger=trigger, gap=gap, **kwargs)
    with patch.object(base, 'RecordedPortfolio', factory):
        return base.execute_episode(entry, 'B', 0, models, vehicle, budget, 600)


def run(source, activity_source, output):
    with scheduler_lock():
        assert base.read(activity_source.parent / 'report.json')['status'] == 'completed'
        carried = base.read(activity_source)['used_seconds']
        if carried >= 2400: raise TimeoutError('无同任务剩余预算')
        output.mkdir(parents=True, exist_ok=False)
        budget = base.old.RunBudget(output, 2400 - carried, used=time.perf_counter() - PROCESS_STARTED)
        parent = base.read(source / 'plan.json')
        bank = base.read(source / 'B/bank.json')
        source_audit = base.read(source / 'B/independent-review.json')
        assert source_audit['bank_sha256'] == base.digest(source / 'B/bank.json')
        metadata, starts, manifest = read_training_tasks()
        excluded = {e['metadata']['task_id'] for e in parent['B_parents'] + parent['B_independent']}
        prior_extra = source.parent / 'neural-exploration-extensions-20261124/B/plan.json'
        if prior_extra.exists(): excluded.update(e['metadata']['task_id'] for e in base.read(prior_extra)['B_independent'])
        fresh = []
        for scene in ('S4_', 'S8_'):
            choices = sorted((i for i, m in enumerate(metadata) if m['scene_name'].startswith(scene)
                and 'recovery' not in m and parent_partition(m['task_id']) == 'holdout' and m['task_id'] not in excluded),
                key=lambda i: base.hashlib.sha256(('confidence-independent-v1|' + metadata[i]['task_id']).encode()).hexdigest())
            for index in choices[:2]:
                fresh.append(dict(scope='training', index=index, root_seed=int(manifest['seed']), metadata=metadata[index],
                                  start=starts[index].tolist(), partition='holdout'))
        assert len(fresh) == 4
        files = [Path(__file__), Path('spec/neural_selection_confidence.md'), source / 'plan.json', source / 'B/bank.json',
                 source / 'B/independent-review.json', source / 'fit-hidden/report.json', activity_source]
        hashes = {**parent['hashes'], **{str(p.resolve()): base.digest(p) for p in files}}
        for name, sha in hashes.items(): assert base.digest(name) == sha, name
        for f in files:
            if f.suffix in ('.py', '.md'):
                target = output / 'source-snapshot' / f.resolve().relative_to(Path.cwd())
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, target)
        write(output / 'plan.json', dict(schema='neural-selection-confidence-v1', source=str(source.resolve()), hashes=hashes,
            carried_seconds=carried, total_limit_seconds=2400, fit_parent_ids=sorted({g['parent_id'] for g in bank['groups'] if g['partition']=='fit'}),
            independent=fresh, trigger_grid=[.01,.05,.1,.25,.4,.65,.8], gap_grid=[.005,.01,.025,.05,.1,.2,.35], S9_read=False))
        storage.atomic_write_json = write
        base.old.atomic_write_json = write
        try:
            old, candidate, fitting, held = reproduce(source, bank, output, budget)
            assert all(choose(old, g['frame'], .65, .35) == g['frame']['selected'] for g in bank['groups'])
            baseline_fit = counts(old, fitting, .65, .35)
            grid = []
            for trigger in (.01,.05,.1,.25,.4,.65,.8):
                for gap in (.005,.01,.025,.05,.1,.2,.35):
                    metrics = counts(candidate, fitting, trigger, gap)
                    grid.append(dict(trigger=trigger, gap=gap, metrics=metrics, eligible=qualified(metrics, baseline_fit)))
            eligible = [r for r in grid if r['eligible']]
            write(output / 'fit-grid.json', dict(baseline=baseline_fit, grid=grid, heldout_used_for_selection=False))
            if not eligible:
                write(output / 'report.json', dict(status='quality_rejected', reason='no_fit_only_confidence_candidate', adopted=False))
                return
            selected = min(eligible, key=lambda r: (r['metrics']['collision'], -r['metrics']['arrived'],
                r['metrics']['switches'], abs(r['trigger']-.65)+abs(r['gap']-.35), -r['trigger'], -r['gap']))
            held_baseline = counts(old, held, .65, .35)
            held_result = counts(candidate, held, selected['trigger'], selected['gap'])
            screened = qualified(held_result, held_baseline)
            write(output / 'screening.json', dict(selected=selected, heldout_baseline=held_baseline, heldout_result=held_result,
                screening_passed=screened, heldout_checks=1))
            if not screened:
                write(output / 'report.json', dict(status='quality_rejected', reason='heldout_confidence_screen', selected=selected,
                    heldout_baseline=held_baseline, heldout_result=held_result, adopted=False))
                return
            models, vehicle = base.Models(parent['protocol']), VehicleConfig(**parent['vehicle'])
            all_rows = []
            for phase, entries in (('pilot', parent['B_parents']), ('independent', fresh)):
                phase_root = output / phase
                phase_root.mkdir()
                items, summaries = [], []
                with storage.exploration_lock(phase_root):
                    store = storage.ExplorationStore(phase_root, budget.check, budget)
                    for entry in entries:
                        for arm in ('old','calibrated'):
                            item = dict(key=f"{entry['index']}-{arm}", entry=entry, arm=arm)
                            def operation(_, item=item):
                                is_old = item['arm']=='old'
                                row = execute(item['entry'], models, vehicle, budget, old if is_old else candidate,
                                    .65 if is_old else selected['trigger'], .35 if is_old else selected['gap'])
                                if is_old and phase=='pilot':
                                    golden,_=storage.verify_unit(source/'B/units'/f"parent-{item['entry']['index']}-baseline")
                                    compare_execution(row,golden,('decisions','success','collision','steps'))
                                return row
                            row,_=store.execute(item['key'],operation)
                            items.append(item)
                            summaries.append(dict(index=entry['index'], partition=entry['partition'], arm=arm,
                                success=row['success'], collision=row['collision'], steps=row['steps']))
                def audit(item,row):
                    calibration.check_static_trace(item['entry'],row,vehicle)
                    if item['arm']=='old' and phase=='pilot':
                        golden,_=storage.verify_unit(source/'B/units'/f"parent-{item['entry']['index']}-baseline")
                        compare_execution(row,golden,('decisions','success','collision','steps'))
                    else:
                        is_old=item['arm']=='old'
                        replay=execute(item['entry'],models,vehicle,budget,old if is_old else candidate,
                            .65 if is_old else selected['trigger'],.35 if is_old else selected['gap'])
                        compare_execution(row,replay,('decisions','success','collision','steps'))
                audit_units(output,phase_root,budget,budget.check,items,audit,preflight=False)
                rows=[r for r in summaries if r['partition']=='holdout']
                originals={r['index']:r for r in rows if r['arm']=='old'}
                updated={r['index']:r for r in rows if r['arm']=='calibrated'}
                gains=sum(not originals[i]['success'] and updated[i]['success'] for i in originals)
                losses=sum(originals[i]['success'] and not updated[i]['success'] for i in originals)
                introduced=sum(not originals[i]['collision'] and updated[i]['collision'] for i in originals)
                passed=gains>losses and introduced==0 and sum(r['collision'] for r in updated.values())<=sum(r['collision'] for r in originals.values())
                phase_report=dict(status='pilot_passed' if passed else 'quality_rejected', rows=summaries,
                    gains=gains,losses=losses,introduced_collisions=introduced,adopted=False)
                write(phase_root/'report.json',phase_report)
                all_rows.append(phase_report)
                if not passed: break
            write(output/'report.json',dict(status='completed',selected=selected,phases=all_rows,adopted=False,S9_read=False))
        finally:
            write(output / 'activity.json', dict(used_seconds=carried+budget.elapsed(),source_used_seconds=carried,
                current_seconds=budget.elapsed(),limit_seconds=2400,source_activity_sha256=base.digest(activity_source)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exploration',type=Path,required=True)
    parser.add_argument('--activity-source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.exploration,args.activity_source,args.output)
