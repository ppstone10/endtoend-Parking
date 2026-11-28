"""双线独立工作进程；并发功能结果和独占耗时结果严格分开。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.neural_ab_tracks import existing_row
from experiments.shared_planner_bank import engine_arguments
from experiments.shared_planner_benefit_io import bounded_atomic_writer
from interfaces import VehicleState
from runtime.parking_episode import ParkingCompletionEngine
from sim import VehicleConfig
from training.reporting import atomic_write_json


SOURCE = Path('runs/verification/shared-planner-benefit-20261123')
write = bounded_atomic_writer(atomic_write_json)


class LaterHeadSource(base.RecordedPortfolio):
    def __init__(self, *args, intervention_step, forced_head, **kwargs):
        super().__init__(*args, **kwargs)
        self.intervention_step = intervention_step
        self.forced_head = forced_head
        self.intervention = None
        self.bev_sha256 = None

    def _predict(self, model, name, bev, state):
        self.bev_sha256 = base.trajectory_digest(bev.data)
        return super()._predict(model, name, bev, state)

    def next_trajectory(self, state):
        original, elapsed = super().next_trajectory(state)
        step = self.mpc.search_counts.get('solves', 0)
        if step != self.intervention_step or self.forced_head is None:
            return original, elapsed
        if self.intervention is not None or self.paths is None:
            raise ValueError('候选干预时刻或同次缓存错误')
        name = self.forced_head
        chosen = self.paths[name]
        decision = self.decisions[-1]
        before = decision['selected']
        self.counts[before] -= 1
        if self.counts[before] == 0:
            del self.counts[before]
        self.counts[name] += 1
        self.used_previous = False
        original_sha = base.trajectory_digest(original.points)
        decision.update(selected=name, global_sha256=base.trajectory_digest(chosen.points))
        self.intervention = dict(step=step, original_head=before, forced_head=name,
            original_sha256=original_sha, forced_sha256=decision['global_sha256'],
            changed=original_sha != decision['global_sha256'], state=state.to_array().tolist(),
            goal=[self._goal.x, self._goal.y, self._goal.yaw], bev_sha256=self.bev_sha256,
            candidates={n: dict(points=p.points.tolist(), dt=p.dt,
                                sha256=base.trajectory_digest(p.points)) for n, p in self.paths.items()})
        return chosen, elapsed


def payload_key(item):
    return item['key']


def execute_item(item, models, vehicle, budget):
    observed = {}
    original_source = base.RecordedPortfolio

    def source_factory(*args, **kwargs):
        source = (LaterHeadSource(*args, intervention_step=item['intervention_step'],
                  forced_head=item['forced_head'], **kwargs) if item['track'] == 'B'
                  else original_source(*args, **kwargs))
        observed['source'] = source
        return source

    def engine_factory(**kwargs):
        engine = ParkingCompletionEngine(completion_check=budget.check, **kwargs)
        observed['engine'] = engine
        return engine

    with patch.object(base, 'RecordedPortfolio', source_factory):
        if item['track'] == 'A':
            with patch.object(base, 'ClosedLoopEngine', engine_factory):
                row = base.execute_episode(item['entry'], 'A', item['seed'], models, vehicle, budget, 600)
        else:
            row = base.execute_episode(item['entry'], 'B', item['seed'], models, vehicle, budget, 600)
    row.update(key=item['key'], track=item['track'], timing_valid=False)
    original = existing_row(item['entry'], item['seed'], item['track'])
    if item['track'] == 'A':
        evidence = observed['engine'].completion_evidence
        row['parking_completion'] = evidence
        prefix = evidence['driving_steps']
        assert prefix == original['steps']
        np.testing.assert_array_equal(row['states'][:prefix + 1], original['states'])
        np.testing.assert_array_equal(row['commands'][:prefix], original['commands'])
        assert row['decisions'] == original['decisions']
    else:
        event = observed['source'].intervention
        row['intervention'] = event
        if item['forced_head'] is not None and event is None:
            raise ValueError('未执行指定干预，不可作成功分支')
        prefix = event['step'] if event else original['steps']
        np.testing.assert_array_equal(row['states'][:prefix + 1], original['states'][:prefix + 1])
        np.testing.assert_array_equal(row['commands'][:prefix], original['commands'][:prefix])
        if event:
            original_query = next(q for q in original['decisions'] if q['step'] == prefix)
            assert event['original_head'] == original_query['selected']
            assert event['original_sha256'] == original_query['global_sha256']
            np.testing.assert_array_equal(event['state'], original['states'][prefix])
        original_queries = [q for q in original['decisions'] if q['step'] < prefix]
        assert [q for q in row['decisions'] if q['step'] < prefix] == original_queries
        if event is None or not event['changed']:
            np.testing.assert_array_equal(row['states'], original['states'])
            np.testing.assert_array_equal(row['commands'], original['commands'])
        row['hit_next_cycle'] = None if event is None else bool(row['collision'] and row['steps'] - prefix <= 10)
        if event:
            # 真值只在完成整个真实执行后用于离线诊断，不进入选轨或控制。
            task = reconstruct_dataset_task(item['entry']['metadata'], root_seed=item['entry']['root_seed'], vehicle=vehicle)
            args, margin = engine_arguments(task, vehicle)
            state = VehicleState.from_array(np.asarray(event['state']))
            for candidate in event['candidates'].values():
                path = base.Trajectory(candidate['points'], candidate['dt'])
                candidate['reference_margin_free'] = bool(margin.check_trajectory(state, path)[0])
                candidate['endpoint_pose_supported'] = bool(args['terminal'].reached(VehicleState(*path.points[-1]), task.goal))
    return row


def check_identity(root):
    plan = base.read(root / 'plan.json')
    for name, sha in plan['hashes'].items():
        if base.digest(name) != sha:
            raise ValueError(f'冻结输入变化：{name}')
    return plan


def functional(root, track):
    plan = check_identity(root)
    output = root / track
    output.mkdir(exist_ok=True)
    budget = base.old.RunBudget(output, 1000)
    models = base.Models(plan['protocol'])
    vehicle = VehicleConfig(**plan['vehicle'])
    identities = {p: (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in plan['hashes']}

    def verify():
        budget.check()
        if (root / 'STOP').exists(): raise RuntimeError('调度STOP')
        if any((Path(p).stat().st_size, Path(p).stat().st_mtime_ns) != v for p, v in identities.items()):
            raise ValueError('运行中输入变化')

    rows = []
    with storage.exploration_lock(output):
        store = storage.ExplorationStore(output, verify, budget)
        for item in plan['work'][track]:
            row, _ = store.execute(payload_key(item), lambda _, it=item: execute_item(it, models, vehicle, budget))
            rows.append(base.public(row))
            write(output / 'progress.json', dict(completed=len(rows), count=len(plan['work'][track])))
        write(output / 'report.json', dict(status='completed', count=len(rows), rows=rows,
              timing_valid=False, plan_sha256=base.digest(root / 'plan.json')))
    from experiments.neural_ab_worker_audit import audit_track
    audit_track(root, track, models, vehicle, budget)


def timing(root):
    plan = check_identity(root)
    output = root / 'timing'
    output.mkdir(exist_ok=False)
    budget = base.old.RunBudget(output, 480)
    models = base.Models(plan['protocol'])
    vehicle = VehicleConfig(**plan['vehicle'])
    tasks = plan['timing_tasks']
    warmup = []
    for arm in ('A', 'B'):
        row = base.execute_episode(tasks[0], arm, 0, models, vehicle, budget, 600)
        warmup.append(dict(arm=arm, steps=row['steps']))
    rows = []
    repetitions = 1 if plan['preflight'] else 2
    for repeat in range(repetitions):
        for index, entry in enumerate(tasks):
            order = ('A', 'B') if (index + repeat) % 2 == 0 else ('B', 'A')
            for arm in order:
                budget.check()
                started = time.perf_counter()
                row = base.execute_episode(entry, arm, 0, models, vehicle, budget, 600)
                wall_seconds = time.perf_counter() - started
                original = existing_row(entry, 0, arm)
                np.testing.assert_array_equal(row['states'], original['states'])
                np.testing.assert_array_equal(row['commands'], original['commands'])
                assert row['decisions'] == original['decisions']
                rows.append(dict(arm=arm, repeat=repeat, index=entry['index'], parent_id=row['parent_id'],
                    success=row['success'], collision=row['collision'], planning_ms=row['selection_ms'],
                    actual_mpc_ms=row['actual_mpc_ms'], framework_wall_seconds=wall_seconds))
                write(output / 'progress.json', dict(completed=len(rows), count=repetitions * len(tasks) * 2))
    metrics = {}
    for arm in ('A', 'B'):
        subset = [r for r in rows if r['arm'] == arm]
        calls = np.concatenate([r['planning_ms'] for r in subset])
        mpc = np.concatenate([r['actual_mpc_ms'] for r in subset])
        metrics[arm] = dict(episodes=len(subset), episode_equal_mean_planning_ms=float(np.mean([np.mean(r['planning_ms']) for r in subset])),
            call_weighted_mean_ms=float(calls.mean()), call_p95_ms=float(np.quantile(calls, .95)),
            call_p99_ms=float(np.quantile(calls, .99)), actual_mpc_mean_ms=float(mpc.mean()),
            framework_wall_mean_seconds=float(np.mean([r['framework_wall_seconds'] for r in subset])))
    write(output / 'report.json', dict(status='completed', exclusive_controlled_workers=True,
        other_system_load_excluded=False, diagnostic_only=True, same_fixed_seed_repetitions=True,
        sample_parent_count=len(tasks), warmup_excluded=warmup, count=len(rows), rows=rows, metrics=metrics,
        plan_sha256=base.digest(root / 'plan.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('track', choices=('A', 'B', 'timing'))
    parser.add_argument('--root', type=Path, required=True)
    cli = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    storage.atomic_write_json = write
    base.old.atomic_write_json = write
    timing(cli.root) if cli.track == 'timing' else functional(cli.root, cli.track)
