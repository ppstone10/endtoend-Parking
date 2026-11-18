"""验证诊断隔离边界；不把局部对照结果当作部署质量。"""
from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from experiments.spatial_collision_diagnosis import (
    ARMS, anchor_first_pose, audit_frozen_context, controller_overrides, summarize_pairs, validate_request,
)
from controller import MPCController
from interfaces import Trajectory, VehicleState


class TestSpatialCollisionDiagnosis(unittest.TestCase):
    def test_anchor_only_changes_first_pose_and_never_mutates_network_output(self):
        points = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], dtype=np.float32)
        original = Trajectory(points.copy(), dt=.2)
        state = VehicleState(-1., -.5, .1, .5, .2)
        anchored = anchor_first_pose(original, state)
        np.testing.assert_allclose(anchored.points[0], state.to_array()[:3])
        np.testing.assert_array_equal(anchored.points[1:], points[1:])
        np.testing.assert_array_equal(original.points, points)
        self.assertEqual(anchored.dt, original.dt)
        self.assertFalse(np.shares_memory(anchored.points, original.points))

    def test_controller_branches_change_only_one_parameter(self):
        self.assertEqual(controller_overrides("raw"), {})
        self.assertEqual(controller_overrides("anchor_first"), {})
        self.assertEqual(controller_overrides("population_320"), {"population": 320})
        self.assertEqual(controller_overrides("omega_cost_020"), {"w_omega": .2})
        with self.assertRaises(ValueError):
            controller_overrides("expert")

    def test_budget_and_protocol_refuse_invalid_or_unpaired_runs(self):
        baseline = dict(status="completed", evaluation=dict(safety_mode="none", max_steps=600,
                        replan_every=10, control_seed=0), episodes=[dict(meta=dict(dataset_index=292))])
        validate_request(baseline, [292], [0], list(ARMS), 30)
        for indices, seeds, arms, seconds in [([292, 292], [0], list(ARMS), 30),
                ([293], [0], list(ARMS), 30), ([292], [1], list(ARMS), 30),
                ([292], [0], ["anchor_first"], 30), ([292], [0], list(ARMS), 3600)]:
            with self.assertRaises(ValueError):
                validate_request(baseline, indices, seeds, arms, seconds)
        baseline["evaluation"]["safety_mode"] = "expert_fallback"
        with self.assertRaises(ValueError):
            validate_request(baseline, [292], [0], list(ARMS), 30)

    def test_summary_preserves_gains_and_regressions(self):
        rows = [dict(arm=arm, seed=0, index=i, success=success, collision=not success)
                for arm, i, success in [("raw", 1, True), ("raw", 2, False),
                                        ("anchor_first", 1, False), ("anchor_first", 2, True)]]
        result = summarize_pairs(rows, ["raw", "anchor_first"], [0])[1]
        self.assertEqual(result["gained"], [2])
        self.assertEqual(result["lost"], [1])
        self.assertEqual(result["count"], 2)

    def test_frozen_context_does_not_modify_controller_rng_or_inputs(self):
        mpc = MPCController(horizon=2, seed=31)
        state = VehicleState(0., 0., 0., 0., 0.)
        controls = np.array([.5, 0., .5, 0.])
        window = np.array([[.05, 0., 0.], [.1, 0., 0.]])
        rng = deepcopy(mpc._rng.bit_generator.state)
        previous = mpc._last_u.copy()
        checker = SimpleNamespace(swept_segment_free=lambda before, after: True)
        result = audit_frozen_context(mpc, controls, window, state, checker, 0)
        self.assertEqual(mpc._rng.bit_generator.state, rng)
        np.testing.assert_array_equal(mpc._last_u, previous)
        np.testing.assert_array_equal(controls, [.5, 0., .5, 0.])
        np.testing.assert_array_equal(window, [[.05, 0., 0.], [.1, 0., 0.]])
        self.assertLessEqual(result["original_cost_polished"]["cost"], result["original"]["cost"])


if __name__ == "__main__":
    unittest.main()
