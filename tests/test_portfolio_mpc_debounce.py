import unittest
from unittest.mock import patch

import numpy as np

from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.portfolio_mpc_debounce import ConfirmedRetryMPC
from experiments.portfolio_mpc_retry import PerceivedRetryMPC
from interfaces import Trajectory, VehicleState


class TestConfirmedRetry(unittest.TestCase):
    def test_weak_alert_waits_for_confirmation_and_direct_alert_does_not(self):
        state = VehicleState(0., 0., 0., 0., 0.)
        path = Trajectory(np.column_stack((np.arange(12) * .2, np.zeros((12, 2)))), dt=.1)
        controller = ConfirmedRetryMPC(seed=5)
        nominal = np.tile([.4, 0.], 10)
        extension = np.tile([.3, 0.], 10)

        def accepted(mpc, initial, ref, state):
            mpc.search_counts.update(solves=1, attempted=1, accepted=1)
            return extension

        with patch.object(PerceivedRetryMPC, '_solve', accepted), patch.object(
                FutureReferenceMPC, '_solve', return_value=nominal):
            controller.observe(np.array([[3.4, 0.]]), 6., 3., .25)
            self.assertEqual(controller.compute(path, state).v, .4)
            self.assertEqual(controller.compute(path, state).v, .3)
            controller.reset()
            self.assertEqual(controller.compute(path, state).v, .4)
            controller.observe(np.array([[3.16, 0.]]), 6., 3., .25)
            self.assertEqual(controller.compute(path, state).v, .3)
            self.assertEqual(controller.search_counts['weak_held'], 2)


if __name__ == '__main__':
    unittest.main()
