import unittest
from types import SimpleNamespace

import numpy as np

from experiments import portfolio_perceived_hold_audit as audit
from interfaces import ControlCmd, GoalPose, VehicleState
from runtime import TerminalChecker
from sim import DifferentialDriveModel, ParkingEnvironment, VehicleConfig
from sim.obstacles import RectangleObstacle


def complete_fixture():
    baseline = {}
    for i in range(300):
        scene = 'S4_dump_area' if i < 50 else ('S8_weigh_station' if i < 61 else 'S1_parking_lot')
        baseline[i] = dict(meta={'scene_name': scene})
    units = audit.expected_units(baseline)
    rows = [dict(index=i, seed=s, method=m, meta=baseline[i]['meta'], success=True,
                 collision=False, failure=None) for i, s, m in units]
    return baseline, rows


def trajectory_fixture(obstacles=None):
    vehicle = VehicleConfig(name='audit_fixture', length=6., width=3., max_v=2.,
                            max_omega=1., collision_margin=.2)
    model = DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    start = np.zeros(5)
    state = VehicleState.from_array(start)
    commands = np.tile([.5, 0.], (20, 1))
    states = []
    for v, omega in commands:
        state = model.step(state, ControlCmd(float(v), float(omega)), .1)
        states.append(state.to_array())
    goal = GoalPose(1., 0., 0.)
    task = SimpleNamespace(task=SimpleNamespace(scene=SimpleNamespace(env=ParkingEnvironment(
        world_size=40., obstacles=obstacles))), goal=goal, tol_pos=.01, tol_yaw=.01)
    terminal = TerminalChecker(task.tol_pos, task.tol_yaw)
    arrays = dict(start=start, states=np.asarray(states), cmds=commands,
                  reference=np.array([[0., 0., 0.], [1., 0., 0.]]))
    row = dict(method='hold', steps=20, success=True, collision=False, failure=None,
        plan=dict(status='planned', reference_points=2), portfolio_counts={'perceived_plan': 2},
        final_pos_err=terminal.pos_err(state, goal), final_yaw_err=terminal.yaw_err(state, goal))
    return row, arrays, start, task, vehicle


class TestFormalAudit(unittest.TestCase):
    def test_expected_denominators_are_300_and_50_11_per_seed(self):
        baseline, rows = complete_fixture()
        self.assertEqual(len(audit.expected_units(baseline)), 844)
        summary = audit.paired_metrics(rows)
        self.assertTrue(summary['formal_gate_passed'])
        self.assertEqual(summary['rates']['seed2/S8_weigh_station/hold']['count'], 11)

    def test_missing_pair_or_duplicate_cannot_be_reported_as_complete(self):
        _, rows = complete_fixture()
        with self.assertRaisesRegex(ValueError, '同种子基线'):
            audit.paired_metrics(rows[1:])
        with self.assertRaisesRegex(ValueError, '重复'):
            audit.paired_metrics(rows + [rows[0]])

    def test_one_lost_success_fails_even_with_high_overall_arrival(self):
        _, rows = complete_fixture()
        rows[1].update(success=False, collision=True, failure='collision')
        summary = audit.paired_metrics(rows)
        self.assertTrue(summary['target_basic_gate_passed'])
        self.assertFalse(summary['formal_gate_passed'])
        self.assertEqual(summary['lost'], [[0, 0]])

    def test_scene_collision_gate_cannot_be_hidden_by_global_rate(self):
        _, rows = complete_fixture()
        for row in rows:
            if row['seed'] == 2 and row['index'] in (50, 51):
                row.update(success=False, collision=True, failure='collision')
        summary = audit.paired_metrics(rows)
        self.assertEqual(summary['lost'], [])
        self.assertFalse(summary['target_basic_gate_passed'])

    def test_actual_commands_reconstruct_saved_states(self):
        row, arrays, start, task, vehicle = trajectory_fixture()
        result = audit.audit_trajectory(row, arrays, start, task, vehicle, 600)
        self.assertEqual(result['steps'], 20)
        self.assertTrue(result['strict_arrived'])
        arrays['cmds'][0, 0] = .4
        with self.assertRaises(AssertionError):
            audit.audit_trajectory(row, arrays, start, task, vehicle, 600)

    def test_margin_intrusion_is_separate_from_contact_and_arrival(self):
        row, arrays, start, task, vehicle = trajectory_fixture(
            [RectangleObstacle(-10., 10., 1.6, 2.)])
        result = audit.audit_trajectory(row, arrays, start, task, vehicle, 600)
        self.assertEqual(result['planning_margin_intrusions'], 20)
        self.assertFalse(result['strict_arrived'])
        self.assertTrue(row['success'])


if __name__ == '__main__':
    unittest.main()
