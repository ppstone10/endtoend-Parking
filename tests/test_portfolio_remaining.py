import unittest

import numpy as np

from experiments.portfolio_remaining import select
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.portfolio_previous_reference import preview_retained
from experiments.portfolio_risk_ranker import choose_candidate
from interfaces import Trajectory, VehicleState
from sim import DifferentialDriveModel


class TestPortfolioRemaining(unittest.TestCase):
    def test_fixed_gate_reproduces_original_selection(self):
        rng = np.random.default_rng(20261118)
        for _ in range(40):
            features = rng.random((5, 13), dtype=np.float32)
            scores = rng.random(5, dtype=np.float32)
            self.assertEqual(select(features, scores, .65, .35), choose_candidate(features, scores))

    def test_lower_trigger_preserves_score_and_movement_requirements(self):
        features = np.zeros((4, 13), dtype=np.float32)
        features[:, 9] = [1., .1, .5, .5]
        scores = np.array([.6, .01, .1, .4], dtype=np.float32)
        self.assertEqual(select(features, scores, .65, .35), 0)
        self.assertEqual(select(features, scores, .55, .35), 2)
        features[2, 9] = .2
        self.assertEqual(select(features, scores, .55, .35), 0)

    def test_retained_preview_uses_current_progress_without_consuming_real_rng(self):
        controller = FutureReferenceMPC(horizon=3, seed=5)
        points = np.column_stack((np.arange(30) * .1, np.zeros((30, 2))))
        path = Trajectory(points, .1)
        model = DifferentialDriveModel()
        state = VehicleState(.9, 0., 0.)
        state = model.step(state, controller.compute(path, state), .1)
        progress = controller._progress_idx
        preview = preview_retained(controller, state)
        self.assertEqual(controller._progress_idx, progress)
        for expected in preview[1:]:
            state = model.step(state, controller.compute(path, state), .1)
            np.testing.assert_allclose(state.to_array()[:3], expected, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
