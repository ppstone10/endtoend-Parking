import unittest
from unittest.mock import patch

import numpy as np

from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.portfolio_mpc_handoff import HorizonRetryMPC, NominalPreviewMPC
from experiments.portfolio_mpc_handoff_joint import JointHandoffMPC
from experiments.portfolio_mpc_retry import PerceivedRetryMPC
from interfaces import Trajectory, VehicleState


class TestPortfolioMPCHandoff(unittest.TestCase):
    def setUp(self):
        self.state = VehicleState(0., 0., 0., 0., 0.)
        self.path = Trajectory(np.column_stack((np.arange(12) * .2, np.zeros((12, 2)))), dt=.1)

    def test_full_horizon_rejects_clearance_shift_to_late_steps(self):
        controller = HorizonRetryMPC(seed=22)
        controller.observe(np.array([[3.7, 0.]]), 6., 3., .25)
        nominal = np.tile([.4, 0.], 10)
        extension = np.r_[np.tile([.2, 0.], 6), np.tile([2., 0.], 4)]

        def accepted(search, initial, ref, state):
            search.search_counts.update(attempted=1, accepted=1)
            return extension

        with patch.object(PerceivedRetryMPC, '_solve', accepted), patch.object(
                FutureReferenceMPC, '_solve', return_value=nominal):
            command = controller.compute(self.path, self.state)
        np.testing.assert_array_equal(controller._last_u, nominal)
        self.assertEqual(command.v, .4)
        self.assertEqual(controller.search_counts['horizon_rejected'], 1)

    def test_horizon_with_clear_tail_preserves_old_search(self):
        controller = HorizonRetryMPC(seed=22)
        old = PerceivedRetryMPC(seed=22)
        for mpc in (old, controller):
            mpc.observe(np.array([[0., 4.]]), 6., 3., .25)
        self.assertEqual(controller.compute(self.path, self.state), old.compute(self.path, self.state))
        self.assertEqual(controller._rng.bit_generator.state, old._rng.bit_generator.state)

    def test_nominal_preview_uses_original_search_even_near_obstacle(self):
        controller = NominalPreviewMPC(seed=22)
        old = FutureReferenceMPC(seed=22)
        controller.observe(np.array([[3.1, 0.]]), 6., 3., .25)
        with patch.object(controller, 'nominal_preview', True):
            self.assertEqual(controller.compute(self.path, self.state), old.compute(self.path, self.state))
        np.testing.assert_array_equal(controller._last_u, old._last_u)
        self.assertFalse(controller.nominal_preview)
        self.assertEqual(controller.search_counts['attempted'], 0)

    def test_joint_routes_execution_and_preview_to_distinct_solvers(self):
        controller = JointHandoffMPC(seed=22)
        with patch.object(HorizonRetryMPC, '_solve', return_value=np.tile([.4, 0.], 10)) as execute:
            self.assertEqual(controller.compute(self.path, self.state).v, .4)
            with patch.object(controller, 'nominal_preview', True), patch.object(
                    FutureReferenceMPC, '_solve', return_value=np.tile([.8, 0.], 10)):
                self.assertEqual(controller.compute(self.path, self.state).v, .8)
            execute.assert_called_once()


if __name__ == '__main__':
    unittest.main()
