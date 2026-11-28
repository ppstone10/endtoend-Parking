"""A的T5占用突变：原触发、提前触发、无事件配对与逐时刻审核。"""
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.neural_exploration_common import setup, audit_units, compare_execution
from experiments.neural_ab_workers import SOURCE, write
from experiments.shared_planner_bank import engine_arguments
from interfaces import ControlCmd, VehicleState
from runtime.dynamic_event import OccupancyEventClock, TimedVehicleModel
from runtime.parking_episode import ParkingCompletionEngine
from sim import VehicleConfig
from sim.obstacles import CircleObstacle


def execute(item, models, vehicle, budget):
    entry = item['entry']
    task = reconstruct_dataset_task(entry['metadata'], root_seed=entry['root_seed'], vehicle=vehicle)
    config = models.parent.model_config if hasattr(models.parent, 'model_config') else {
        k: v for k, v in models.shared.model_config.items() if k != 'head_names'}
    _, pipeline = base.old.sensor_components(task.task, vehicle, model_config=config)
    args, margin = engine_arguments(task, vehicle)
    start = VehicleState.from_array(np.asarray(entry['start']))
    event = None if item['variant'] == 'off' else task.task.dynamic_event
    assert item['variant'] == 'off' or event is not None
    clock = OccupancyEventClock(task.task.scene.env, start, task.goal, event, args['collision_checker'], margin,
        trigger_progress=.2 if item['variant'] == 'early' else None)
    args['vehicle_model'] = TimedVehicleModel(args['vehicle_model'], clock)
    controller = base.old.ProfiledMPC(dt=.1, horizon=10, seed=entry['index'], **vehicle.mpc_kwargs())
    source = base.RecordedPortfolio(pipeline, models.predictors, base.NAMES, budget, controller, models.head, vehicle)
    capture = pipeline.capture_bev
    with patch.object(pipeline, 'capture_bev', lambda x, y, yaw: clock.capture(capture, pipeline, x, y, yaw)):
        engine = ParkingCompletionEngine(mpc=controller, source=source, max_steps=600, completion_check=budget.check, **args)
        result = engine.run(start, task.goal)
    row = dict(key=item['key'], index=entry['index'], variant=item['variant'], parent_id=task.task.task_id,
        success=bool(result.success), collision=bool(result.collision), failure=result.failure, steps=result.steps,
        states=np.asarray([start.to_array(), *[s.to_array() for s in result.record.states]]),
        commands=np.asarray([[c.v, c.omega] for c in result.record.cmds]).reshape(-1, 2), decisions=source.decisions,
        completion=engine.completion_evidence, applied=clock.applied, clock_steps=clock.steps, clock_queries=clock.queries,
        margin_steps=sum(not s['margin_free'] for s in clock.steps), timing_valid=False)
    assert result.collision == any(s['collision'] for s in clock.steps)
    if item['variant'] == 'off':
        old, _ = storage.verify_unit(SOURCE / 'units' / base.key_for(entry, 0, 'A'))
        n = row['completion']['driving_steps']
        np.testing.assert_array_equal(row['states'][:n + 1], old['states'])
        np.testing.assert_array_equal(row['commands'][:n], old['commands'])
        assert row['decisions'] == old['decisions']
    return row


def audit(item, row, models, vehicle, budget):
    entry = item['entry']
    task = reconstruct_dataset_task(entry['metadata'], root_seed=entry['root_seed'], vehicle=vehicle)
    args, margin = engine_arguments(task, vehicle)
    event = task.task.dynamic_event if item['variant'] != 'off' else None
    states, commands = row['states'], row['commands']
    assert len(states) == len(commands) + 1 == row['steps'] + 1
    expected_step = None
    if event:
        trigger = .2 if item['variant'] == 'early' else event.trigger_progress
        axis = np.array([task.goal.x, task.goal.y]) - states[0, :2]
        for step, state in enumerate(states[:-1]):
            progress = float(np.clip(np.dot(state[:2] - states[0, :2], axis) / np.dot(axis, axis), 0, 1))
            if progress >= trigger:
                expected_step = step
                break
    assert (row['applied']['step'] if row['applied'] else None) == expected_step
    hits, margins = 0, 0
    for step, (before, cmd, after) in enumerate(zip(states[:-1], commands, states[1:], strict=True)):
        if expected_step == step:
            task.task.scene.env.obstacles.append(CircleObstacle(event.x, event.y, event.radius, kind=event.obstacle_kind))
            assert row['applied']['spawn_physical_overlap'] == (not args['collision_checker'].pose_free(*before[:3]))
            assert row['applied']['spawn_margin_overlap'] == (not margin.pose_free(*before[:3]))
            np.testing.assert_array_equal(row['applied']['pose'], before[:3])
        np.testing.assert_array_equal(args['vehicle_model'].step(VehicleState.from_array(before), ControlCmd(*cmd), .1).to_array(), after)
        hit = not args['collision_checker'].swept_segment_free(before[:3], after[:3])
        safe_margin = margin.swept_segment_free(before[:3], after[:3])
        assert row['clock_steps'][step] == dict(step=step, event_active=expected_step is not None and step >= expected_step,
                                               collision=hit, margin_free=safe_margin)
        hits += hit
        margins += not safe_margin
    assert bool(hits) == row['collision'] and margins == row['margin_steps']
    for query in row['clock_queries']:
        assert query['event_active'] == (expected_step is not None and query['step'] >= expected_step)
    replay = execute(item, models, vehicle, budget)
    compare_execution(row, replay, ('decisions', 'completion', 'applied', 'clock_steps', 'clock_queries', 'success', 'collision'))


def run(root, preflight=False):
    plan, output, budget, verify = setup(root, 'A')
    models, vehicle = base.Models(plan['protocol']), VehicleConfig(**plan['vehicle'])
    items = plan['A_work'][:3] if preflight else plan['A_work']
    rows = []
    with storage.exploration_lock(output):
        store = storage.ExplorationStore(output, verify, budget)
        for item in items:
            row, _ = store.execute(item['key'], lambda _, item=item: execute(item, models, vehicle, budget))
            rows.append({k: v for k, v in row.items() if k not in ('states', 'commands', 'decisions', 'clock_steps')})
            write(output / 'progress.json', dict(completed=len(rows), count=len(items)))
    audit_units(root, output, budget, verify, items, lambda item, row: audit(item, row, models, vehicle, budget), preflight=preflight)
    suffix = '-preflight' if preflight else ''
    write(output / f'report{suffix}.json', dict(status='completed', count=len(rows), rows=rows, diagnostic_only=True,
        plan_sha256=base.digest(root / 'plan.json')))
