import unittest

import numpy as np
import torch

from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.kinematic_prefix_probe import integrate_prefix
from experiments.reference_progress import ClockProgressMPC, StartAtIssueMPC
from interfaces import ControlCmd, Trajectory, VehicleState
from sim import DifferentialDriveModel


class TestReferenceProgress(unittest.TestCase):
    def test_new_reference_uses_issue_time_even_if_later_point_is_closer(self):
        points = np.column_stack((np.arange(12) * .1, np.zeros((12, 2))))
        state = VehicleState(.7, 0., 0.)
        first = Trajectory(points, dt=.1)
        second = Trajectory(points.copy(), dt=.1)
        for cls, expected in ((FutureReferenceMPC, (7, 8, 7)),
                              (StartAtIssueMPC, (0, 4, 0)),
                              (ClockProgressMPC, (0, 1, 0))):
            with self.subTest(controller=cls.__name__):
                controller = cls(horizon=2)
                actual = []
                for trajectory in (first, first, second):
                    controller.compute(trajectory, state)
                    actual.append(controller._progress_idx)
                self.assertEqual(tuple(actual), expected)

    def test_bounded_prefix_matches_two_sim_ticks_including_reverse_and_pivot(self):
        logits = torch.tensor([[[-.6, .45], [0., -30.], [.4, .1]]], dtype=torch.float64)
        limits = torch.tensor([2., 1.], dtype=torch.float64)
        states = integrate_prefix(logits, .2, limits)[0]
        simulation = DifferentialDriveModel()
        state = VehicleState(0., 0., 0.)
        expected = [state.to_array()[:3]]
        for v, omega in (logits[0].tanh() * limits).tolist():
            state = simulation.step(state, ControlCmd(v, omega), .1)
            state = simulation.step(state, ControlCmd(v, omega), .1)
            expected.append(state.to_array()[:3])
        np.testing.assert_allclose(states.numpy(), expected, atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
