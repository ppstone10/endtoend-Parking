import unittest
from copy import deepcopy
from unittest.mock import patch

import numpy as np

from experiments.portfolio_mpc_handoff import NominalPreviewMPC
from experiments.portfolio_occupancy_filter import OccupancyFilteredMPC, pose_gaps, swept_gaps
from experiments.portfolio_occupancy_sweep import interval_gaps
from experiments.portfolio_corridor_filter import corridor_evidence
from types import SimpleNamespace
from experiments import portfolio_perceived_plan_probe as perceived
from interfaces import Trajectory
from experiments.portfolio_square_cell_filter import square_separations, square_swept_gaps
from experiments.portfolio_square_cell_screen import reusable
from experiments import portfolio_perceived_hold_formal as formal
from tempfile import TemporaryDirectory
from pathlib import Path
from interfaces import VehicleState


class TestOccupancyFilter(unittest.TestCase):
    def test_rectangle_distance_sees_side_and_corner(self):
        points = np.array([[3.3, 1.9]])
        self.assertAlmostEqual(float(pose_gaps(np.zeros(3), points, [3., 1.5])), .5)
        self.assertLess(float(pose_gaps(np.zeros(3), np.array([[2., 1.]]), [3., 1.5])), 0.)

    def test_rigid_transform_preserves_gap(self):
        poses = np.array([[1., 2., .3], [2., -1., -.6]])
        points = np.array([[2., 4.], [-3., 1.]])
        theta = .8
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        moved = poses.copy(); moved[:, :2] = poses[:, :2] @ rotation.T + [5., -2.]; moved[:, 2] += theta
        np.testing.assert_allclose(pose_gaps(poses, points, [3., 1.5]),
            pose_gaps(moved, points @ rotation.T + [5., -2.], [3., 1.5]), atol=1e-12)

    def test_sweep_rejects_between_endpoint_collision(self):
        state = VehicleState(0., 0., 0., 0., 0.)
        # Small footprint crosses a point even though both end poses are free.
        controls = np.array([[2., 0.]])
        value = swept_gaps(controls, state, np.array([[1., 0.]]), [.1, .1], 1., 1)
        self.assertLess(value[0], 0.)

    def test_zero_sequence_preserves_current_gap(self):
        state = VehicleState(0., 0., 0., 0., 0.)
        points = np.array([[0., 1.6]])
        value = swept_gaps(np.zeros((1, 20)), state, points, [3., 1.5], .1, 10)
        self.assertAlmostEqual(value[0], .1)

    def test_directional_bound_preserves_tangent_translation(self):
        state = VehicleState(0., 0., 0., 0., 0.)
        points = np.array([[0., 1.6]])
        controls = np.tile([.5, 0.], (1, 10))
        value = interval_gaps(controls, state, points, [3., 1.5], .1, 10)
        self.assertAlmostEqual(value[0], .1)

    def test_directional_bound_covers_dense_rotating_footprints(self):
        state = VehicleState(0., 0., .4, 0., 0.)
        points = np.array([[3., 2.], [1., -2.], [-3., 1.]])
        commands = np.array([[2., 1.], [-2., -.8], [0., 1.], [.5, 0.]])
        bound = interval_gaps(commands, state, points, [3., 1.5], .1, 1)
        for j, (v, omega) in enumerate(commands):
            t = np.linspace(0., .1, 501)
            poses = np.column_stack((v * np.cos(.4) * t, v * np.sin(.4) * t, .4 + omega * t))
            dense = pose_gaps(poses, points, [3., 1.5]).min()
            self.assertLessEqual(bound[j], dense + 1e-12)

    def test_corridor_requires_two_long_parallel_sides(self):
        axis = np.arange(-6., 6., .25)
        points = np.concatenate([np.column_stack((axis, np.full(len(axis), side))) for side in (-2., 2.)])
        state = VehicleState(0., 0., 0., 0., 0.); goal = SimpleNamespace(yaw=0.)
        self.assertTrue(corridor_evidence(points, state, goal, 6., 3., .25))
        self.assertFalse(corridor_evidence(points[points[:, 1] > 0], state, goal, 6., 3., .25))
        self.assertFalse(corridor_evidence(points[np.abs(points[:, 0]) < 3.], state, goal, 6., 3., .25))

    def test_corridor_gate_is_rigid_transform_invariant(self):
        axis = np.arange(-6., 6., .25)
        points = np.concatenate([np.column_stack((axis, np.full(len(axis), side))) for side in (-2., 2.)])
        theta = .7
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        moved = points @ rotation.T + [5., -3.]
        self.assertTrue(corridor_evidence(moved, VehicleState(5., -3., theta, 0., 0.),
                                         SimpleNamespace(yaw=theta), 6., 3., .25))

    def test_perceived_plan_uses_only_bev_obstacles_and_local_coordinates(self):
        bev = SimpleNamespace(data=np.array([[[1., 0.], [0., 1.]]]), channels=['occupancy'],
                              extent=(1., 1., 1., 1.), resolution=1.)
        vehicle = SimpleNamespace(length=6., planner_kwargs=lambda: {'vehicle_length':6., 'vehicle_width':3.})
        state = VehicleState(5., -3., np.pi/2, 0., 0.)
        goal = SimpleNamespace(x=5., y=-1., yaw=np.pi/2)
        def construct(env, **kwargs):
            self.assertEqual(len(env.obstacles), 2)
            self.assertEqual(kwargs['collision_margin'], 0.)
            self.assertEqual(kwargs['max_planning_time_s'], 2.)
            def plan(start, local_goal):
                np.testing.assert_allclose([start.x,start.y,start.yaw], [0.,0.,0.])
                np.testing.assert_allclose([local_goal.x,local_goal.y,local_goal.yaw], [2.,0.,0.], atol=1e-12)
                return Trajectory(np.array([[0.,0.,0.],[2.,0.,0.]]), .2)
            return SimpleNamespace(plan=plan)
        with patch.object(perceived, 'HybridAStarPlanner', side_effect=construct):
            path, count = perceived.perceived_reference(bev,state,goal,vehicle)
        self.assertEqual(count, 2)
        np.testing.assert_allclose(path.points[-1],[5.,-1.,np.pi/2])

    def test_square_area_keeps_real_parallel_clearance(self):
        points = np.array([[0.,1.65]])
        gap = square_separations(np.zeros(3), points, [3.,1.5], .125, 0.)
        self.assertAlmostEqual(float(gap), .025)
        self.assertLess(float(pose_gaps(np.zeros(3), points, [3.,1.5])) - .25/np.sqrt(2.), 0.)

    def test_rotated_square_uses_capture_orientation(self):
        points = np.array([[0.,1.66]])
        self.assertGreater(float(square_separations(np.zeros(3),points,[3.,1.5],.125,0.)),0.)
        self.assertLess(float(square_separations(np.zeros(3),points,[3.,1.5],.125,np.pi/4)),0.)

    def test_square_sweep_is_conservative_against_dense_motion(self):
        state = VehicleState(0.,0.,.4,0.,0.)
        points = np.array([[3.,2.],[1.,-2.],[-3.,1.]])
        commands = np.array([[2.,1.],[-2.,-.8],[0.,1.],[.5,0.]])
        bound = square_swept_gaps(commands,state,points,[3.,1.5],.1,1,.125,-.2)
        for j,(v,omega) in enumerate(commands):
            t = np.linspace(0.,.1,501)
            poses = np.column_stack((v*np.cos(.4)*t,v*np.sin(.4)*t,.4+omega*t))
            dense = square_separations(poses,points,[3.,1.5],.125,-.2).min()
            self.assertLessEqual(bound[j],dense+1e-12)

    def test_reuse_requires_every_actual_solve_to_bypass_filter(self):
        self.assertTrue(reusable(dict(filter_counts={},filter_events=[])))
        self.assertFalse(reusable(dict(filter_counts={'solves':1},filter_events=[])))
        self.assertFalse(reusable(dict(filter_counts={},filter_events=[{'selected':'zero'}])))

    def test_formal_gate_rejects_one_lost_success_and_scene_regression(self):
        rows=[]
        for seed in (0,1,2):
            for i in range(300 if seed==0 else 61):
                scene='S4_dump_area' if i<50 else ('S8_weigh_station' if i<61 else 'S1_parking_lot')
                for method in ('baseline','hold'):
                    rows.append(dict(index=i,seed=seed,method=method,meta={'scene_name':scene},
                                     success=True,collision=False,failure=None))
        self.assertTrue(formal.summaries(rows,False)['formal_gate_passed'])
        rows[1].update(success=False,failure='timeout')
        self.assertFalse(formal.summaries(rows,False)['formal_gate_passed'])
        rows[1].update(success=True,failure=None)
        for row in rows:
            if row['seed']==1 and row['index'] in (50,51) and row['method']=='hold':
                row.update(success=False,collision=True,failure='collision')
                matching=next(r for r in rows if r['seed']==1 and r['index']==row['index'] and r['method']=='baseline')
                matching.update(success=False,collision=True,failure='collision')
        # No paired success was lost, but this scene still misses the collision target.
        summary=formal.summaries(rows,False)
        self.assertEqual(summary['lost'],[])
        self.assertFalse(summary['formal_gate_passed'])

    def test_formal_stop_does_not_reset_consumed_budget(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);budget=formal.FormalBudget(root,100.,21600.)
            (root/'STOP').touch()
            with self.assertRaisesRegex(RuntimeError,'STOP'):budget.check()
            self.assertGreaterEqual(budget.elapsed(),100.)

    def test_nominal_preview_is_exact_parent_and_does_not_filter(self):
        mpc = OccupancyFilteredMPC(seed=7)
        mpc.observe(np.array([[3.05, 0.]]), 6., 3., .25)
        parent = NominalPreviewMPC(seed=7); parent.observe(mpc.points, 6., 3., .25)
        ref = np.tile([1., 0., 0.], (10, 1)); state = VehicleState(0., 0., 0., 0., 0.)
        with patch.object(mpc, 'nominal_preview', True), patch.object(parent, 'nominal_preview', True):
            np.testing.assert_array_equal(mpc._solve(np.zeros(20), ref, state), parent._solve(np.zeros(20), ref, state))
        self.assertFalse(mpc.filter_counts)
        self.assertEqual(mpc._rng.bit_generator.state, parent._rng.bit_generator.state)

    def test_clear_original_sequence_and_rng_are_preserved(self):
        mpc = OccupancyFilteredMPC(seed=11)
        mpc.observe(np.array([[0., 6.]]), 6., 3., .25)
        parent = deepcopy(mpc)
        ref = np.tile([1., 0., 0.], (10, 1)); state = VehicleState(0., 0., 0., 0., 0.)
        expected = NominalPreviewMPC._solve(parent, np.zeros(20), ref, state)
        np.testing.assert_array_equal(mpc._solve(np.zeros(20), ref, state), expected)
        self.assertEqual(mpc._rng.bit_generator.state, parent._rng.bit_generator.state)
        self.assertFalse(mpc.filter_events)

    def test_dangerous_mean_is_replaced_without_advancing_rng(self):
        mpc = OccupancyFilteredMPC(seed=13)
        mpc.observe(np.array([[3.2, 0.]]), 6., 3., .25)
        initial_rng = deepcopy(mpc._rng.bit_generator.state)
        dangerous = np.tile([2., 0.], 10)
        def nominal(_initial, _ref, _state):
            mpc._filter_bank.append((np.stack([dangerous, np.zeros(20)]), np.array([0., 1.])))
            return dangerous
        ref = np.tile([1., 0., 0.], (10, 1)); state = VehicleState(0., 0., 0., 0., 0.)
        with patch.object(NominalPreviewMPC, '_solve', side_effect=nominal):
            actual = mpc._solve(np.zeros(20), ref, state)
        self.assertLessEqual(actual[0], .5)
        self.assertEqual(mpc._rng.bit_generator.state, initial_rng)
        self.assertEqual(mpc.filter_counts['triggered'], 1)
        event = mpc.filter_events[0]
        self.assertGreaterEqual(event['selected_gap'] + 1e-10, event['threshold'])


if __name__ == '__main__':
    unittest.main()
