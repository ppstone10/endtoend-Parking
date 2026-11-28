"""双线工作进程的独立动力学/几何判分与完整确定性重放。"""
from __future__ import annotations

import numpy as np

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.neural_ab_workers import execute_item, write
from experiments.shared_planner_bank import engine_arguments
from interfaces import ControlCmd, VehicleState


def audit_track(root, track, models, vehicle, budget):
    plan = base.read(root / 'plan.json')
    output = root / track
    report = base.read(output / 'report.json')
    reviews = []
    for item, public in zip(plan['work'][track], report['rows'], strict=True):
        budget.check()
        row, _ = storage.verify_unit(output / 'units' / item['key'])
        assert base.public(row) == public
        task = reconstruct_dataset_task(item['entry']['metadata'], root_seed=item['entry']['root_seed'], vehicle=vehicle)
        args, margin = engine_arguments(task, vehicle)
        states, commands = row['states'], row['commands']
        assert len(states) == len(commands) + 1 == row['steps'] + 1
        hits = 0
        violations = int(not margin.pose_free(*states[0, :3]))
        for before, command, after in zip(states[:-1], commands, states[1:], strict=True):
            predicted = args['vehicle_model'].step(VehicleState.from_array(before), ControlCmd(*command), .1)
            np.testing.assert_array_equal(predicted.to_array(), after)
            hits += not args['collision_checker'].swept_segment_free(before[:3], after[:3])
            violations += not margin.swept_segment_free(before[:3], after[:3])
        assert bool(hits) == row['collision'] and violations == row['margin_steps']
        pose = args['terminal'].reached(VehicleState.from_array(states[-1]), task.goal)
        if track == 'A':
            completion = row['parking_completion']
            start = completion['driving_steps']
            tail = states[start + 1:]
            assert len(tail) == completion['completion_steps']
            if completion['pose_success']:
                np.testing.assert_array_equal(commands[start:], np.zeros((len(tail), 2)))
                held = 0.
                for state in tail:
                    acceptable = args['terminal'].reached(VehicleState.from_array(state), task.goal)
                    held = held + .1 if acceptable and abs(state[3]) <= .01 and abs(state[4]) <= .01 else 0.
                assert abs(held - completion['held_seconds']) < 1e-12
                expected = bool(not hits and pose and held + 1e-12 >= 2.)
            else:
                assert len(tail) == 0
                expected = False
            assert row['success'] == completion['complete'] == expected
        else:
            assert bool(not hits and pose) == row['success']
            event = row['intervention']
            if event:
                state = VehicleState.from_array(states[event['step']])
                np.testing.assert_array_equal(state.to_array(), event['state'])
                assert event['goal'] == [task.goal.x, task.goal.y, task.goal.yaw]
                for candidate in event['candidates'].values():
                    path = base.Trajectory(candidate['points'], candidate['dt'])
                    assert candidate['sha256'] == base.trajectory_digest(path.points)
                    assert bool(margin.check_trajectory(state, path)[0]) == candidate['reference_margin_free']
                    assert bool(args['terminal'].reached(VehicleState(*path.points[-1]), task.goal)) == candidate['endpoint_pose_supported']
        replay = execute_item(item, models, vehicle, budget)
        np.testing.assert_array_equal(row['states'], replay['states'])
        np.testing.assert_array_equal(row['commands'], replay['commands'])
        for name in ('success', 'collision', 'steps', 'decisions', 'selected_heads',
                     'parking_completion' if track == 'A' else 'intervention'):
            assert row[name] == replay[name], name
        reviews.append(dict(key=item['key'], transitions=row['steps'], verified=True,
            completed_sha256=base.digest(output / 'units' / item['key'] / 'completed.json')))
        write(output / 'audit-progress.json', dict(completed=len(reviews), count=report['count']))
    assert len(reviews) == report['count'] == len(plan['work'][track])
    write(output / 'independent-review.json', dict(status='verified', count=len(reviews), rows=reviews,
        report_sha256=base.digest(output / 'report.json'), plan_sha256=base.digest(root / 'plan.json')))
    print(dict(track=track, status='verified', count=len(reviews)), flush=True)
