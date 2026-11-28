"""已观测动态障碍后的四个原生神经参考单次干预，继承累计预算。"""
from __future__ import annotations
import time
PROCESS_STARTED = time.perf_counter()

import argparse
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import neural_response_cadence as response
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.neural_exploration_common import audit_units, compare_execution
from sim import VehicleConfig


class CandidateSource(base.RecordedPortfolio):
    def __init__(self, *args, forced_head, **kwargs):
        super().__init__(*args, **kwargs)
        self.forced_head, self.intervention = forced_head, None
        self.current_paths, self.bev = {}, None

    def _predict(self, model, name, bev, state):
        path = super()._predict(model, name, bev, state)
        self.current_paths[name], self.bev = path, bev
        return path

    def next_trajectory(self, state):
        self.current_paths = {}
        original, elapsed = super().next_trajectory(state)
        if self.mpc.search_counts['solves'] != 10:
            return original, elapsed
        for name, model in zip(self.names, self.predictors, strict=True):
            if name not in self.current_paths:
                self._predict(model, name, self.bev, state)
        chosen = self.current_paths[self.forced_head]
        before = self.decisions[-1]['selected']
        self.counts[before] -= 1
        if self.counts[before] == 0: del self.counts[before]
        self.counts[self.forced_head] += 1
        self.used_previous = False
        self.decisions[-1].update(selected=self.forced_head, global_sha256=base.trajectory_digest(chosen.points))
        self.intervention = dict(step=10, original_head=before, forced_head=self.forced_head,
            original_sha256=base.trajectory_digest(original.points), chosen_sha256=base.trajectory_digest(chosen.points),
            bev_sha256=base.trajectory_digest(self.bev.data), state=state.to_array().tolist(),
            candidates={n: base.trajectory_digest(p.points) for n, p in self.current_paths.items()})
        return chosen, elapsed


def execute(item, models, vehicle, budget):
    observed = {}
    def factory(*args, **kwargs):
        source = CandidateSource(*args, forced_head=item['head'], **kwargs)
        observed['source'] = source
        return source
    with patch.object(base, 'RecordedPortfolio', factory):
        row = response.execute(item, models, vehicle, budget)
    row['intervention'] = observed['source'].intervention
    assert row['intervention'] is not None
    return row


def run(source, output, activity_source=None, hold_reference=False, extra_sources=()):
    with scheduler_lock():
        source_plan = base.read(source / 'A/plan.json')
        activity_path = activity_source or source / 'activity.json'
        source_activity = base.read(activity_path)
        assert base.read(source / 'report.json')['status'] == 'completed'
        carried = source_activity['used_seconds']
        if carried >= 2400: raise TimeoutError('同任务预算无剩余')
        output.mkdir(parents=True, exist_ok=False)
        budget = base.old.RunBudget(output, 2400 - carried, used=time.perf_counter() - PROCESS_STARTED)
        plan = base.read(Path(source_plan['source']) / 'plan.json')
        models, vehicle = base.Models(plan['protocol']), VehicleConfig(**plan['vehicle'])
        files = [Path(__file__), Path('spec/neural_response_cadence.md'), activity_path,
            source / 'A/report.json', source / 'A/independent-review.json']
        files.extend(extra_sources)
        hashes = {**plan['hashes'], **{str(p.resolve()): base.digest(p) for p in files}}
        for name, sha in hashes.items(): assert base.digest(name) == sha, name
        for f in files:
            if f.suffix in ('.py', '.md'):
                target = output / 'source-snapshot' / f.resolve().relative_to(Path.cwd())
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, target)
        entries = {i['entry']['index']: i['entry'] for i in source_plan['items']}
        items = [dict(key=f'a-{index}-q10-{head}', entry=entries[index], replan_every=10, event=True, head=head)
                 for index in (44, 289) for head in base.NAMES]
        write(output / 'plan.json', dict(schema='neural-dynamic-candidates-v1', source=str(source.resolve()),
            carried_seconds=carried, items=items, hashes=hashes, total_limit_seconds=2400,
            hold_reference=hold_reference, S9_read=False))
        storage.atomic_write_json = write
        base.old.atomic_write_json = write
        def verify(): budget.check()
        def checked_execute(item):
            row = execute(item, models, vehicle, budget)
            golden, _ = storage.verify_unit(source / 'A/units' / f"a-{item['entry']['index']}-k10-event1")
            np.testing.assert_array_equal(row['states'][:11], golden['states'][:11])
            np.testing.assert_array_equal(row['commands'][:10], golden['commands'][:10])
            assert row['intervention']['original_sha256'] == next(q['global_sha256'] for q in golden['decisions'] if q['step'] == 10)
            if row['intervention']['chosen_sha256'] == row['intervention']['original_sha256']:
                if hold_reference:
                    n = min(20, row['steps'], golden['steps'])
                    np.testing.assert_array_equal(row['states'][:n+1], golden['states'][:n+1])
                    np.testing.assert_array_equal(row['commands'][:n], golden['commands'][:n])
                else:
                    np.testing.assert_array_equal(row['states'], golden['states'])
                    np.testing.assert_array_equal(row['commands'], golden['commands'])
            if hold_reference:
                assert all(q['global_sha256'] == row['intervention']['chosen_sha256'] for q in row['decisions'] if q['step'] >= 10)
            return row
        try:
            rows = []
            with storage.exploration_lock(output):
                store = storage.ExplorationStore(output, verify, budget)
                for item in items:
                    row, _ = store.execute(item['key'], lambda _, item=item: checked_execute(item))
                    rows.append({k: v for k, v in row.items() if k not in ('states', 'commands', 'decisions', 'clock_steps', 'clock_queries')})
                    write(output / 'progress.json', dict(completed=len(rows), count=len(items)))
            for index in (44, 289):
                events = [r['intervention'] for r in rows if r['index'] == index]
                assert len(events) == 4
                for event in events:
                    for field in ('bev_sha256', 'state', 'candidates', 'original_sha256'):
                        assert event[field] == events[0][field], field
            def audit(item, row):
                observed = {}
                def factory(*args, **kwargs):
                    src = CandidateSource(*args, forced_head=item['head'], **kwargs)
                    observed['source'] = src
                    return src
                with patch.object(base, 'RecordedPortfolio', factory):
                    response.audit(item, row, models, vehicle, budget)
                assert row['intervention'] == observed['source'].intervention
            audit_units(output, output, budget, verify, items, audit, preflight=False)
            write(output / 'report.json', dict(status='completed', rows=rows, count=len(rows),
                source=str(source.resolve()), diagnostic_only=True, policy_adopted=False, S9_read=False))
        finally:
            write(output / 'activity.json', dict(used_seconds=carried + budget.elapsed(), limit_seconds=2400,
                source_used_seconds=carried, current_seconds=budget.elapsed(),
                source_activity_sha256=base.digest(activity_path)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.source, args.output)
