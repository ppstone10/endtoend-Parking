"""在不提供事件通知的前提下对照神经重规划周期，并继承同任务预算。"""
from __future__ import annotations

import time
PROCESS_STARTED = time.perf_counter()

import argparse
from contextlib import nullcontext
from pathlib import Path
import shutil
from unittest.mock import patch

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.neural_ab_scheduler import scheduler_lock
from experiments.neural_ab_workers import write
from experiments.neural_exploration_common import audit_units, compare_execution
from experiments.shared_planner_bank import engine_arguments
from interfaces import ControlCmd, VehicleState
from runtime.dynamic_event import OccupancyEventClock, TimedVehicleModel
from runtime.parking_episode import ParkingCompletionEngine
from sim import VehicleConfig
from sim.obstacles import CircleObstacle


class FirstStepClock(OccupancyEventClock):
    def update(self, state):
        if self.event is None or self.applied is not None or self.step_count < 1:
            return
        self.obstacle = CircleObstacle(self.event.x, self.event.y, self.event.radius, kind=self.event.obstacle_kind)
        self.env.obstacles.append(self.obstacle)
        self.applied = dict(step=self.step_count, time_seconds=self.step_count * .1, trigger_step=1,
            progress=self.progress(state), pose=state.to_array()[:3].tolist(),
            spawn_physical_overlap=not self.physical.pose_free(state.x, state.y, state.yaw),
            spawn_margin_overlap=not self.margin.pose_free(state.x, state.y, state.yaw))


def execute(item, models, vehicle, budget):
    entry = item['entry']
    task = reconstruct_dataset_task(entry['metadata'], root_seed=entry['root_seed'], vehicle=vehicle)
    config = {k: v for k, v in models.shared.model_config.items() if k != 'head_names'}
    _, pipeline = base.old.sensor_components(task.task, vehicle, model_config=config)
    args, margin = engine_arguments(task, vehicle)
    args['replan_every'] = item['replan_every']
    start = VehicleState.from_array(np.asarray(entry['start']))
    event = task.task.dynamic_event if item['event'] else None
    clock = FirstStepClock(task.task.scene.env, start, task.goal, event, args['collision_checker'], margin)
    args['vehicle_model'] = TimedVehicleModel(args['vehicle_model'], clock)
    controller = base.old.ProfiledMPC(dt=.1, horizon=10, seed=entry['index'], **vehicle.mpc_kwargs())
    source = base.RecordedPortfolio(pipeline, models.predictors, base.NAMES, budget, controller, models.head, vehicle)
    original_capture = pipeline.capture_bev
    with patch.object(pipeline, 'capture_bev', lambda x, y, yaw: clock.capture(original_capture, pipeline, x, y, yaw)):
        engine = ParkingCompletionEngine(mpc=controller, source=source, max_steps=300, completion_check=budget.check, **args)
        result = engine.run(start, task.goal)
    return dict(key=item['key'], index=entry['index'], replan_every=item['replan_every'], event_enabled=item['event'],
        success=bool(result.success), collision=bool(result.collision), failure=result.failure, steps=result.steps,
        states=np.asarray([start.to_array(), *[s.to_array() for s in result.record.states]]),
        commands=np.asarray([[c.v, c.omega] for c in result.record.cmds]).reshape(-1, 2), decisions=source.decisions,
        applied=clock.applied, clock_steps=clock.steps, clock_queries=clock.queries, completion=engine.completion_evidence,
        planning_calls=len(source.decisions), margin_steps=sum(not s['margin_free'] for s in clock.steps), timing_valid=False)


def audit(item, row, models, vehicle, budget):
    entry = item['entry']
    task = reconstruct_dataset_task(entry['metadata'], root_seed=entry['root_seed'], vehicle=vehicle)
    args, margin = engine_arguments(task, vehicle)
    applied_step = 1 if item['event'] and row['steps'] > 1 else None
    assert (row['applied']['step'] if row['applied'] else None) == applied_step
    hits, margins = 0, 0
    for step, (a, cmd, b) in enumerate(zip(row['states'][:-1], row['commands'], row['states'][1:], strict=True)):
        if step == applied_step:
            event = task.task.dynamic_event
            task.task.scene.env.obstacles.append(CircleObstacle(event.x, event.y, event.radius, kind=event.obstacle_kind))
            assert row['applied']['spawn_physical_overlap'] == (not args['collision_checker'].pose_free(*a[:3]))
        np.testing.assert_array_equal(args['vehicle_model'].step(VehicleState.from_array(a), ControlCmd(*cmd), .1).to_array(), b)
        hit = not args['collision_checker'].swept_segment_free(a[:3], b[:3])
        free = margin.swept_segment_free(a[:3], b[:3])
        assert row['clock_steps'][step] == dict(step=step, event_active=applied_step is not None and step >= applied_step,
                                               collision=hit, margin_free=free)
        hits += hit
        margins += not free
    assert bool(hits) == row['collision'] and margins == row['margin_steps']
    replay = execute(item, models, vehicle, budget)
    compare_execution(row, replay, ('success', 'collision', 'decisions', 'applied', 'clock_steps', 'clock_queries', 'completion'))


def run(source, output, scheduler_owned=False):
    with (nullcontext() if scheduler_owned else scheduler_lock()):
        assert (source / 'report.json').exists(), '源多阶段作业尚未退出'
        source_plan = base.read(source / 'plan.json')
        activity = base.read(source / 'activity.json')
        assert all(e['end'] is not None for e in activity['events'])
        carried = activity['used_seconds']
        if not 0 <= carried < 2400: raise TimeoutError('同任务累计预算无剩余')
        output.mkdir(parents=True, exist_ok=False)
        budget = base.old.RunBudget(output, 2400 - carried, used=time.perf_counter() - PROCESS_STARTED)
        files = [source / 'plan.json', source / 'report.json', source / 'activity.json', Path(__file__),
                 Path('spec/neural_response_cadence.md')]
        hashes = dict(source_plan['hashes'])
        hashes.update({str(p.resolve()): base.digest(p) for p in files})
        for name, sha in hashes.items():
            assert base.digest(name) == sha, name
            path = Path(name)
            if path.suffix in ('.py', '.md', '.ps1'):
                target = output / 'source-snapshot' / path.relative_to(Path.cwd())
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        entries = {item['entry']['index']: item['entry'] for item in source_plan['A_work']}
        items = [dict(key=f'a-{index}-k{period}-event{int(event)}', entry=entries[index], replan_every=period, event=event)
                 for index in (44, 289) for period, event in ((1, False), (10, True), (1, True))]
        write(output / 'plan.json', dict(schema='neural-response-cadence-v1', source=str(source.resolve()),
            carried_seconds=carried, total_limit_seconds=2400, hashes=hashes, items=items,
            max_driving_steps=300, S9_read=False))
        storage.atomic_write_json = write
        base.old.atomic_write_json = write
        def verify():
            budget.check()
        models, vehicle = base.Models(source_plan['protocol']), VehicleConfig(**source_plan['vehicle'])
        try:
            with storage.exploration_lock(output):
                store = storage.ExplorationStore(output, verify, budget)
                rows = []
                for item in items:
                    row, _ = store.execute(item['key'], lambda _, item=item: execute(item, models, vehicle, budget))
                    rows.append({k: v for k, v in row.items() if k not in ('states', 'commands', 'decisions', 'clock_steps')})
                    write(output / 'progress.json', dict(completed=len(rows), count=len(items)))
            audit_units(output, output, budget, verify, items,
                lambda item, row: audit(item, row, models, vehicle, budget), preflight=False)
            write(output / 'report.json', dict(status='completed', count=len(rows), rows=rows, diagnostic_only=True,
                total_activity_seconds=carried + budget.elapsed(), S9_read=False))
        finally:
            write(output / 'activity.json', dict(used_seconds=carried + budget.elapsed(), source_used_seconds=carried,
                current_seconds=budget.elapsed(), limit_seconds=2400, source_activity_sha256=base.digest(source / 'activity.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.source, args.output)
