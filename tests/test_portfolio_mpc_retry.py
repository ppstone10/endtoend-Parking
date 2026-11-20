from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.portfolio_mpc_retry import PerceivedRetryMPC
from interfaces import Trajectory, VehicleState


class TestPerceivedRetry(unittest.TestCase):
    def setUp(self):
        self.state = VehicleState(0., 0., 0., 0., 0.)
        self.path = Trajectory(np.column_stack((np.arange(12) * .2, np.zeros((12, 2)))), dt=.1)

    def test_without_nearby_returns_matches_frozen_search(self):
        original = FutureReferenceMPC(seed=19)
        candidate = PerceivedRetryMPC(seed=19)
        candidate.observe(np.array([[0., 4.]]), 6., 3., .25)
        self.assertEqual(candidate.compute(self.path, self.state), original.compute(self.path, self.state))
        np.testing.assert_array_equal(candidate._last_u, original._last_u)
        self.assertEqual(candidate._rng.bit_generator.state, original._rng.bit_generator.state)
        self.assertEqual(candidate.search_counts['attempted'], 0)

    def test_retry_preserves_original_random_stream_and_has_same_preview(self):
        candidate = PerceivedRetryMPC(seed=23)
        reference = FutureReferenceMPC(seed=23)
        candidate.observe(np.array([[3.25, 0.]]), 6., 3., .25)
        preview = deepcopy(candidate)
        self.assertEqual(preview.compute(self.path, self.state), candidate.compute(self.path, self.state))
        reference.compute(self.path, self.state)
        self.assertEqual(candidate._rng.bit_generator.state, reference._rng.bit_generator.state)
        self.assertEqual(candidate.population, 80)
        self.assertEqual(candidate.search_counts['attempted'], 1)

    def test_accepts_safer_motion_but_rejects_stop_and_worse_clearance(self):
        for retry_speed, accepted in ((.5, True), (0., False), (1.5, False)):
            with self.subTest(retry_speed=retry_speed):
                candidate = PerceivedRetryMPC(seed=1)
                candidate.observe(np.array([[3.50, 0.]]), 6., 3., .25)
                nominal = np.tile([1., 0.], 10)
                retry = np.tile([retry_speed, 0.], 10)

                def solve(controller, initial, ref, state):
                    return retry if controller.population == 320 else nominal

                with patch.object(FutureReferenceMPC, '_solve', solve), patch.object(
                        FutureReferenceMPC, '_batch_cost', return_value=np.array([1., 1.])):
                    command = candidate.compute(self.path, self.state)
                self.assertEqual(candidate.search_counts['attempted'], 1)
                self.assertEqual(candidate.search_counts['accepted'], int(accepted))
                self.assertEqual(command.v, retry_speed if accepted else 1.)


if __name__ == '__main__':
    unittest.main()
