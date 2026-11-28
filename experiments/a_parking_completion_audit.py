"""独立重放停车续接；不调用ParkingCompletion的计时/完成判定。"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

from experiments import shared_planner_benefit as base
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.exploration_store import verify_unit
from experiments.shared_planner_bank import engine_arguments
from experiments.shared_planner_benefit_io import bounded_atomic_writer
from interfaces import ControlCmd, VehicleState
from sim import VehicleConfig
from training.reporting import atomic_write_json


def audit(output: Path):
    plan = base.read(output / 'plan.json')
    report = base.read(output / 'report.json')
    for name, sha in plan['hashes'].items():
        current = Path(name)
        snapshot = output / 'source-snapshot' / current.relative_to(Path.cwd())
        if not any(f.is_file() and base.digest(f) == sha for f in (current, snapshot)):
            raise ValueError(f'冻结输入无法解析：{name}')
    source = Path(plan['source'])
    source_plan = base.read(source / 'plan.json')
    source_report = base.read(source / 'report.json')
    source_audit = base.read(source / 'independent-review.json')
    assert source_audit['status'] == 'verified'
    assert source_audit['report_sha256'] == base.digest(source / 'report.json')
    expected = {(r['scope'], r['index'], r['seed']) for r in source_report['episodes']
                if r['arm'] == 'A' and r['success']}
    tasks = {(t['scope'], t['index']): t for t in source_plan['tasks']}
    vehicle = VehicleConfig(**plan['vehicle'])
    assert plan['vehicle'] == source_plan['vehicle']
    params = plan['parameters']
    assert params == dict(max_abs_v=.01, max_abs_omega=.01, hold_seconds=2., dt=.1)
    seen = set()
    transitions = 0
    margin_failures = 0
    for row in report['outcomes']:
        identity = (row['scope'], row['index'], row['seed'])
        assert identity in expected and identity not in seen
        seen.add(identity)
        entry = tasks[identity[:2]]
        unit = source / 'units' / base.key_for(entry, row['seed'], 'A')
        prefix, _ = verify_unit(unit)
        assert base.digest(unit / 'completed.json') == row['source_unit_sha256']
        assert prefix['success'] and prefix['parent_id'] == row['parent_id']
        states = np.asarray(row['states'])
        commands = np.asarray(row['commands'])
        assert states.shape == (21, 5) and commands.shape == (20, 2)
        np.testing.assert_array_equal(states[0], prefix['states'][-1])
        task = reconstruct_dataset_task(entry['metadata'], root_seed=entry['root_seed'], vehicle=vehicle)
        args, margin = engine_arguments(task, vehicle)
        held = 0.
        for before, command, after in zip(states[:-1], commands, states[1:]):
            np.testing.assert_array_equal(command, [0., 0.])
            predicted = args['vehicle_model'].step(VehicleState.from_array(before), ControlCmd(*command), params['dt'])
            np.testing.assert_array_equal(predicted.to_array(), after)
            np.testing.assert_array_equal(before[:3], after[:3])
            pos_error = math.hypot(after[0] - task.goal.x, after[1] - task.goal.y)
            yaw_error = abs(math.atan2(math.sin(after[2] - task.goal.yaw), math.cos(after[2] - task.goal.yaw)))
            assert pos_error < task.tol_pos and yaw_error < task.tol_yaw
            assert abs(after[3]) <= params['max_abs_v'] and abs(after[4]) <= params['max_abs_omega']
            assert args['collision_checker'].pose_free(*after[:3])
            held += params['dt']
            transitions += 1
        margin_free = bool(margin.pose_free(*states[-1, :3]))
        assert margin_free == row['margin_free']
        margin_failures += not margin_free
        assert row['complete'] and row['physical_free'] and held + 1e-12 >= params['hold_seconds']
        assert abs(held - row['held_seconds']) < 1e-12
    assert seen == expected and len(seen) == report['count'] == 858
    assert transitions == report['transitions'] == 17160
    review = dict(status='verified', count=len(seen), transitions=transitions,
                  margin_infringement_count=margin_failures,
                  report_sha256=base.digest(output / 'report.json'),
                  plan_sha256=base.digest(output / 'plan.json'),
                  auditor_sha256=base.digest(Path(__file__)),
                  complete_road_reexecuted=False, dynamics='instantaneous_velocity_command_static_world')
    bounded_atomic_writer(atomic_write_json)(output / 'independent-review.json', review)
    print(review, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args().output)
