"""已审核共享候选银行的近端标签对照；不重新生成轨迹标签。"""
from copy import deepcopy
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import neural_exploration_common as common
from experiments import shared_selection_calibration as calibration
from experiments.neural_ab_workers import write
from experiments.shared_planner_bank import read_training_tasks
from training.shared_planner_data import parent_partition


def prepare(source, output):
    parent = base.read(source / 'plan.json')
    report = base.read(source / 'report.json')
    output.mkdir(parents=True, exist_ok=False)
    copied = output / 'B'
    copied.mkdir()
    shutil.copyfile(source / 'B/bank.json', copied / 'bank.json')
    bank = base.read(copied / 'bank.json')
    review = base.read(source / 'B/independent-review.json')
    assert review['bank_sha256'] == base.digest(copied / 'bank.json')
    audit = {r['key']: r for r in review['units']}
    for group in bank['groups']:
        for row in group['outcomes']:
            unit = source / 'B/units' / row['key']
            assert audit[row['key']]['completed_sha256'] == base.digest(unit / 'completed.json')
            payload, _ = storage.verify_unit(unit)
            step = group['frame']['step']
            assert row['collision'] == payload['collision'] and row['success'] == payload['success']
            assert row['hit_next_cycle'] == bool(payload['collision'] and payload['steps'] - step <= 10)
            assert payload['frames'][0] == group['frame']
    for entry in parent['B_parents']:
        name = f"parent-{entry['index']}-baseline"
        shutil.copytree(source / 'B/units' / name, copied / 'units' / name)
        assert base.digest(copied / 'units' / name / 'completed.json') == base.digest(source / 'B/units' / name / 'completed.json')
    metadata, starts, manifest = read_training_tasks()
    forbidden = {e['metadata']['task_id'] for e in parent['B_parents'] + parent['B_independent']}
    independent = []
    for scene in ('S4_', 'S8_'):
        choices = sorted((i for i, m in enumerate(metadata) if m['scene_name'].startswith(scene) and 'recovery' not in m
            and m['task_id'] not in forbidden and parent_partition(m['task_id']) == 'holdout'),
            key=lambda i: base.hashlib.sha256(('risk-horizon-independent-v1|' + metadata[i]['task_id']).encode()).hexdigest())
        for index in choices[:2]:
            independent.append(dict(scope='training', index=index, root_seed=int(manifest['seed']), metadata=metadata[index],
                                    start=starts[index].tolist(), partition='holdout'))
    assert len(independent) == 4
    plan = dict(parent, schema='neural-risk-horizon-v1', B_independent=independent,
                source=str(source.resolve()), target='collision_within_next_10_controls')
    files = [Path(__file__), Path('spec/neural_risk_horizons.md'), source / 'plan.json', source / 'B/bank.json',
             source / 'B/independent-review.json', source / 'activity.json', source / 'report.json']
    plan['hashes'] = {**parent['hashes'], **{str(p.resolve()): base.digest(p) for p in files}}
    for name, sha in plan['hashes'].items():
        assert base.digest(name) == sha, name
    write(output / 'plan.json', plan)
    return plan, bank


def fit(source, output, bank, train_hidden, remaining):
    directory = output / 'fit'
    directory.mkdir()
    fit_groups = [g for g in bank['groups'] if g['partition'] == 'fit']
    held = [g for g in bank['groups'] if g['partition'] == 'holdout']
    head = base.old.short.load_head(base.old.full.HEAD)
    baseline = calibration.selection_counts(head, held)
    examples = [(feature, row['hit_next_cycle']) for g in fit_groups
                for feature, row in zip(g['frame']['features'], g['outcomes'], strict=True)]
    x = torch.tensor([f for f, _ in examples], dtype=torch.float32)
    y = torch.tensor([label for _, label in examples], dtype=torch.float32)
    recoverable = any(next(r for r in g['outcomes'] if r['head'] == g['frame']['selected'])['collision']
                      and any(r['success'] for r in g['outcomes']) for g in held)
    if not 0 < int(y.sum()) < len(y) or not recoverable:
        result = dict(status='quality_rejected', reason='near_cycle_labels_or_heldout_coverage', trained=False,
            fit_samples=len(y), near_cycle_positives=int(y.sum()), baseline=baseline)
        write(directory / 'report.json', result)
        return result
    net, center, scale = deepcopy(head)
    for p in net[0].parameters(): p.requires_grad_(train_hidden)
    parameters = list(net.parameters()) if train_hidden else list(net[2].parameters())
    anchors = [p.detach().clone() for p in parameters]
    hidden = {n: p.detach().clone() for n, p in net[0].named_parameters()}
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum()) / y.sum())
    optimizer = torch.optim.Adam(parameters, lr=.005)
    x = (x - center) / scale
    budget = base.old.RunBudget(directory, remaining)
    history, best, selected = [], None, None
    for update in range(1, 201):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(net(x).squeeze(-1), y) + .01 * sum((p - a).square().mean() for p, a in zip(parameters, anchors, strict=True))
        if not bool(torch.isfinite(loss)): raise ValueError('近端风险拟合非有限')
        loss.backward()
        optimizer.step()
        if update % 20 == 0:
            metrics = calibration.selection_counts((net.eval(), center, scale), held)
            accepted = metrics['arrived'] >= baseline['arrived'] and metrics['collision'] <= baseline['collision'] and metrics['introduced'] == 0 and metrics['recovered'] >= 1
            history.append(dict(update=update, loss=float(loss.detach()), metrics=metrics, screening_passed=accepted))
            rank = (metrics['collision'], -metrics['arrived'], float(loss.detach()))
            if accepted and (best is None or rank < best): best, selected = rank, deepcopy(net.state_dict())
    if not train_hidden: assert all(torch.equal(p, hidden[n]) for n, p in net[0].named_parameters())
    if selected is not None:
        net.load_state_dict(selected)
        torch.save(dict(weights=net.state_dict(), center=center, scale=scale, diagnostic_only=True,
            data_sha256=base.digest(source / 'B/bank.json'), target='collision_within_next_10_controls'), directory / 'candidate.pt')
    result = dict(status='screening_passed' if selected is not None else 'quality_rejected', trained=True, history=history,
        target='collision_within_next_10_controls', hidden_frozen=not train_hidden,
        fit_samples=len(y), near_cycle_positives=int(y.sum()), baseline=baseline, adopted=False)
    write(directory / 'report.json', result)
    return result


def run(source, output):
    activity = base.read(source / 'activity.json')
    remaining = 2400 - activity['used_seconds']
    if remaining <= 0: raise TimeoutError('无共享探索预算')
    plan, bank = prepare(source, output)
    train_hidden = (source / 'fit-hidden/report.json').exists()
    report = fit(source, output, bank, train_hidden, remaining)
    if report['status'] == 'screening_passed':
        write(output / 'selected-calibration.json', dict(directory='fit', candidate_sha256=base.digest(output / 'fit/candidate.pt'),
              bank_sha256=base.digest(output / 'B/bank.json')))
        class RemainingBudget(common.Budget):
            def __init__(self, root, out):
                super().__init__(root, out)
                self.limit = remaining
        with patch.object(common, 'Budget', RemainingBudget):
            calibration.closure(output)
            if base.read(output / 'closure/report.json')['status'] == 'pilot_passed':
                calibration.closure(output, independent=True)
    write(output / 'report.json', dict(status='completed', fit=report, source=str(source.resolve()),
        closure=base.read(output / 'closure/report.json') if (output / 'closure/report.json').exists() else None,
        independent=base.read(output / 'independent/report.json') if (output / 'independent/report.json').exists() else None,
        accepted_model=False, S9_read=False))
