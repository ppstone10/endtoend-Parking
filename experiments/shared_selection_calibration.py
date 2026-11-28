"""共享候选的训练侧滚动标签及冻结隐藏层的外部风险校准。"""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.neural_exploration_common import setup, audit_units, compare_execution
from experiments.neural_ab_workers import write
from experiments.shared_planner_bank import engine_arguments
from interfaces import ControlCmd, VehicleState
from sim import VehicleConfig


def choose_frame(head, frame):
    names = frame['names']
    features = np.asarray(frame['features'], dtype=np.float32)
    risks = base.old.short.probabilities(*head, features)
    selected = base.old.select(features[:4], risks[:4], .65, .35)
    if risks[0] >= .65 and selected == 0 and 'previous' in names:
        previous = names.index('previous')
        if base.old.select(features[[0, previous]], risks[[0, previous]], .65, .35) == 1:
            selected = previous
    return names[selected]


class TrainingSource(base.RecordedPortfolio):
    def __init__(self, *args, target_step=None, forced_head=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_step, self.forced_head = target_step, forced_head
        self.frames, self.intervention = [], None
        self.bev = None

    def _predict(self, model, name, bev, state):
        self.bev = bev
        return super()._predict(model, name, bev, state)

    def next_trajectory(self, state):
        previous = self.mpc._progress_traj
        allow_previous = previous is not None and not self.used_previous
        original, elapsed = super().next_trajectory(state)
        step = self.mpc.search_counts['solves']
        if self.target_step is not None and step != self.target_step:
            return original, elapsed
        paths = dict(self.paths)
        if allow_previous: paths['previous'] = previous
        returns = base.old.short.occupied_in_world(self.bev, state)
        with patch.object(self.mpc, 'nominal_preview', True):
            features = [self._features(returns, base.old.preview_retained(self.mpc, state) if n == 'previous'
                        else self._preview(state, path), path) for n, path in paths.items()]
        frame = dict(step=step, state=state.to_array().tolist(), goal=[self._goal.x, self._goal.y, self._goal.yaw],
            bev_sha256=base.trajectory_digest(self.bev.data), names=list(paths), features=np.stack(features).tolist(),
            selected=self.decisions[-1]['selected'], original_sha256=base.trajectory_digest(original.points),
            candidates={n: dict(points=p.points.tolist(), dt=p.dt, sha256=base.trajectory_digest(p.points)) for n, p in paths.items()})
        assert choose_frame(self.head, frame) == frame['selected'], '特征重算未复现原选择'
        self.frames.append(frame)
        if self.forced_head is None:
            return original, elapsed
        assert self.intervention is None
        name = self.forced_head
        chosen = paths[name]
        self.counts[frame['selected']] -= 1
        if self.counts[frame['selected']] == 0: del self.counts[frame['selected']]
        self.counts[name] += 1
        self.used_previous = name == 'previous'
        self.decisions[-1].update(selected=name, global_sha256=base.trajectory_digest(chosen.points))
        self.intervention = dict(step=step, forced_head=name,
            changed=base.trajectory_digest(chosen.points) != frame['original_sha256'])
        return chosen, elapsed


def execute(entry, models, vehicle, budget, *, step=None, head=None):
    observed = {}
    def factory(*args, **kwargs):
        source = TrainingSource(*args, target_step=step, forced_head=head, **kwargs)
        observed['source'] = source
        return source
    with patch.object(base, 'RecordedPortfolio', factory):
        row = base.execute_episode(entry, 'B', 0, models, vehicle, budget, 600)
    source = observed['source']
    row.update(frames=source.frames, intervention=source.intervention, partition=entry['partition'], timing_valid=False)
    return row


def audit_static(entry, row, models, vehicle, budget, step, head):
    check_static_trace(entry, row, vehicle)
    replay = execute(entry, models, vehicle, budget, step=step, head=head)
    compare_execution(row, replay, ('frames', 'intervention', 'decisions', 'success', 'collision', 'steps'))


def check_static_trace(entry, row, vehicle):
    task = reconstruct_dataset_task(entry['metadata'], root_seed=entry['root_seed'], vehicle=vehicle)
    args, margin = engine_arguments(task, vehicle)
    hits = 0
    violations = int(not margin.pose_free(*row['states'][0, :3]))
    for a, cmd, b in zip(row['states'][:-1], row['commands'], row['states'][1:], strict=True):
        np.testing.assert_array_equal(args['vehicle_model'].step(VehicleState.from_array(a), ControlCmd(*cmd), .1).to_array(), b)
        hits += not args['collision_checker'].swept_segment_free(a[:3], b[:3])
        violations += not margin.swept_segment_free(a[:3], b[:3])
    assert bool(hits) == row['collision'] and violations == row['margin_steps']
    assert bool(not hits and args['terminal'].reached(VehicleState.from_array(row['states'][-1]), task.goal)) == row['success']


def query_steps(baseline):
    steps = [f['step'] for f in baseline['frames']]
    return sorted({steps[0], steps[len(steps) // 2], steps[max(0, len(steps) - 3)]})


def collect(root, preflight=False):
    plan, output, budget, verify = setup(root, 'B')
    models, vehicle = base.Models(plan['protocol']), VehicleConfig(**plan['vehicle'])
    parents = plan['B_parents'][:1] if preflight else plan['B_parents']
    items, groups = [], []
    with storage.exploration_lock(output):
        store = storage.ExplorationStore(output, verify, budget)
        for entry in parents:
            baseline_key = f"parent-{entry['index']}-baseline"
            baseline, _ = store.execute(baseline_key, lambda _, e=entry: execute(e, models, vehicle, budget))
            items.append(dict(key=baseline_key, entry=entry, step=None, head=None))
            steps = [0] if preflight else query_steps(baseline)
            for step in steps:
                frame = next(f for f in baseline['frames'] if f['step'] == step)
                outcomes = []
                for name in frame['names']:
                    key = f"parent-{entry['index']}-q{step}-{name}"
                    row, _ = store.execute(key, lambda _, e=entry, s=step, n=name: execute(e, models, vehicle, budget, step=s, head=n))
                    assert row['intervention'] is not None
                    np.testing.assert_array_equal(row['states'][:step + 1], baseline['states'][:step + 1])
                    np.testing.assert_array_equal(row['commands'][:step], baseline['commands'][:step])
                    assert row['frames'][0] == frame
                    if not row['intervention']['changed']:
                        np.testing.assert_array_equal(row['states'], baseline['states'])
                        np.testing.assert_array_equal(row['commands'], baseline['commands'])
                    items.append(dict(key=key, entry=entry, step=step, head=name))
                    task = reconstruct_dataset_task(entry['metadata'], root_seed=entry['root_seed'], vehicle=vehicle)
                    args, margin = engine_arguments(task, vehicle)
                    candidate = frame['candidates'][name]
                    path = base.Trajectory(candidate['points'], candidate['dt'])
                    outcomes.append(dict(head=name, key=key, success=row['success'], collision=row['collision'],
                        hit_next_cycle=bool(row['collision'] and row['steps'] - step <= 10), margin_steps=row['margin_steps'],
                        reference_margin_free=bool(margin.check_trajectory(VehicleState.from_array(np.asarray(frame['state'])), path)[0]),
                        endpoint_pose_supported=bool(args['terminal'].reached(VehicleState(*path.points[-1]), task.goal))))
                groups.append(dict(parent_id=entry['metadata']['task_id'], index=entry['index'], partition=entry['partition'],
                                   frame=frame, outcomes=outcomes))
                write(output / 'progress.json', dict(completed_parents=len({g['parent_id'] for g in groups}),
                    frames=len(groups), units=len(items), parent_count=len(parents)))
    audit_units(root, output, budget, verify, items,
        lambda item, row: audit_static(item['entry'], row, models, vehicle, budget, item['step'], item['head']), preflight=preflight)
    suffix = '-preflight' if preflight else ''
    write(output / f'bank{suffix}.json', dict(status='audited', parents=[e['metadata']['task_id'] for e in parents],
        groups=groups, count=len(items), plan_sha256=base.digest(root / 'plan.json'),
        model_sha256=base.digest(base.POLICY), diagnostic_only=True))
    review_path = output / f'independent-review{suffix}.json'
    review = base.read(review_path)
    review['bank_sha256'] = base.digest(output / f'bank{suffix}.json')
    write(review_path, review)
    write(output / f'report{suffix}.json', dict(status='completed', count=len(items), frames=len(groups), parents=len(parents)))


def selection_counts(head, groups):
    counts = dict(frames=0, arrived=0, collision=0, recovered=0, introduced=0)
    for group in groups:
        frame = group['frame']
        selected = choose_frame(head, frame)
        by_name = {r['head']: r for r in group['outcomes']}
        old, new = by_name[frame['selected']], by_name[selected]
        counts['frames'] += 1
        counts['arrived'] += int(new['success'])
        counts['collision'] += int(new['collision'])
        counts['recovered'] += int(old['collision'] and new['success'])
        counts['introduced'] += int(not old['collision'] and new['collision'])
    return counts


def fit(root, full_hidden=False):
    plan, output, budget, verify = setup(root, 'fit-hidden' if full_hidden else 'fit')
    bank = base.read(root / 'B/bank.json')
    audit = base.read(root / 'B/independent-review.json')
    assert bank['status'] == 'audited' and bank['count'] == audit['count']
    assert audit['bank_sha256'] == base.digest(root / 'B/bank.json')
    assert bank['plan_sha256'] == base.digest(root / 'plan.json')
    assert bank['model_sha256'] == base.digest(base.POLICY)
    groups = bank['groups']
    fit_groups = [g for g in groups if g['partition'] == 'fit']
    held = [g for g in groups if g['partition'] == 'holdout']
    old_head = base.old.short.load_head(base.old.full.HEAD)
    baseline = selection_counts(old_head, held)
    examples = [(f, row['collision']) for g in fit_groups for f, row in zip(g['frame']['features'], g['outcomes'], strict=True)]
    x = torch.tensor([f for f, _ in examples], dtype=torch.float32)
    y = torch.tensor([hit for _, hit in examples], dtype=torch.float32)
    eligibility = bool(0 < y.sum() < len(y) and any(
        next(r for r in g['outcomes'] if r['head'] == g['frame']['selected'])['collision']
        and any(r['success'] for r in g['outcomes']) for g in held))
    if not eligibility:
        write(output / 'report.json', dict(status='quality_rejected', reason='label_or_holdout_recovery_coverage',
            baseline=baseline, fit_samples=len(y), fit_collisions=int(y.sum()), trained=False))
        return
    net, center, scale = deepcopy(old_head)
    hidden = {n: p.detach().clone() for n, p in net[0].named_parameters()}
    for p in net[0].parameters(): p.requires_grad_(full_hidden)
    parameters = list(net.parameters()) if full_hidden else list(net[2].parameters())
    anchors = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.Adam(parameters, lr=.005)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum()) / y.sum())
    x = (x - center) / scale
    history, selected_state = [], None
    best = None
    for update in range(1, 201):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(net(x).squeeze(-1), y) + .01 * sum((p - a).square().mean() for p, a in zip(parameters, anchors, strict=True))
        if not bool(torch.isfinite(loss)): raise ValueError('非有限校准loss')
        loss.backward()
        optimizer.step()
        if update % 20 == 0:
            metrics = selection_counts((net.eval(), center, scale), held)
            accepted = (metrics['arrived'] >= baseline['arrived'] and metrics['collision'] <= baseline['collision']
                        and metrics['introduced'] == 0 and metrics['recovered'] >= 1)
            history.append(dict(update=update, loss=float(loss.detach()), metrics=metrics, screening_passed=accepted))
            rank = (metrics['collision'], -metrics['arrived'], float(loss.detach()))
            if accepted and (best is None or rank < best):
                best, selected_state = rank, deepcopy(net.state_dict())
    if not full_hidden:
        assert all(torch.equal(p, hidden[n]) for n, p in net[0].named_parameters())
    if selected_state is not None:
        net.load_state_dict(selected_state)
        torch.save(dict(weights=net.state_dict(), center=center, scale=scale,
            data_sha256=base.digest(root / 'B/bank.json'), frozen_trajectory_sha256=base.digest(base.POLICY),
            diagnostic_only=True), output / 'candidate.pt')
    write(output / 'report.json', dict(status='screening_passed' if selected_state is not None else 'quality_rejected',
        baseline=baseline, history=history, trained=True, fit_samples=len(y), fit_collisions=int(y.sum()),
        fit_parent_ids=sorted({g['parent_id'] for g in fit_groups}), heldout_parent_ids=sorted({g['parent_id'] for g in held}),
        hidden_frozen=not full_hidden, candidate_adopted=False))


def closure(root, independent=False):
    plan, output, budget, verify = setup(root, 'independent' if independent else 'closure')
    selected_fit = base.read(root / 'selected-calibration.json')['directory']
    assert selected_fit in ('fit', 'fit-hidden')
    fit_report = base.read(root / selected_fit / 'report.json')
    if fit_report['status'] != 'screening_passed':
        write(output / 'report.json', dict(status='not_started', reason='calibration_screening_not_passed'))
        return
    models, vehicle = base.Models(plan['protocol']), VehicleConfig(**plan['vehicle'])
    original_head = models.head
    candidate = base.old.short.load_head(root / selected_fit / 'candidate.pt')
    parents = plan['B_independent'] if independent else plan['B_parents']
    items, rows = [], []
    with storage.exploration_lock(output):
        store = storage.ExplorationStore(output, verify, budget)
        for entry in parents:
            for arm in ('old', 'calibrated'):
                key = f"parent-{entry['index']}-{arm}"
                def operation(_, e=entry, a=arm):
                    models.head = original_head if a == 'old' else candidate
                    if a == 'old' and not independent:
                        original, _ = storage.verify_unit(root / 'B/units' / f"parent-{e['index']}-baseline")
                        return original
                    return base.execute_episode(e, 'B', 0, models, vehicle, budget, 600)
                row, _ = store.execute(key, operation)
                items.append(dict(key=key, entry=entry, arm=arm))
                rows.append(dict(key=key, index=entry['index'], partition=entry['partition'], arm=arm,
                    success=row['success'], collision=row['collision'], steps=row['steps']))
    def audit_closure(item, row):
        models.head = original_head if item['arm'] == 'old' else candidate
        check_static_trace(item['entry'], row, vehicle)
        if item['arm'] == 'old' and not independent:
            original, _ = storage.verify_unit(root / 'B/units' / f"parent-{item['entry']['index']}-baseline")
            compare_execution(row, original, ('decisions', 'success', 'collision', 'steps'))
            return
        # 重放正常选择器，不使用训练时的一次干预源。
        replay = base.execute_episode(item['entry'], 'B', 0, models, vehicle, budget, 600)
        compare_execution(row, replay, ('decisions', 'success', 'collision', 'steps'))
    audit_units(root, output, budget, verify, items, audit_closure, preflight=False)
    held = [r for r in rows if r['partition'] == 'holdout']
    baseline = {r['index']: r for r in held if r['arm'] == 'old'}
    new = {r['index']: r for r in held if r['arm'] == 'calibrated'}
    gains = sum(not baseline[i]['success'] and new[i]['success'] for i in baseline)
    losses = sum(baseline[i]['success'] and not new[i]['success'] for i in baseline)
    introduced = sum(not baseline[i]['collision'] and new[i]['collision'] for i in baseline)
    passed = gains > losses and introduced == 0 and sum(r['collision'] for r in new.values()) <= sum(r['collision'] for r in baseline.values())
    write(output / 'report.json', dict(status='pilot_passed' if passed else 'quality_rejected', rows=rows,
        heldout_gains=gains, heldout_losses=losses, heldout_introduced_collisions=introduced,
        candidate_adopted=False, independent_generalization_claim=False))
