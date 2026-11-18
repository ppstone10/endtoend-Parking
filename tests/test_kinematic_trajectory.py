import unittest

import numpy as np
import torch

from experiments.kinematic_trajectory import project_points, project_prediction
from interfaces import ControlCmd, VehicleState
from model.prediction import TrajectoryPrediction
from sim import DifferentialDriveModel


class TestKinematicTrajectory(unittest.TestCase):
    def test_readout_preserves_executable_forward_reverse_and_pivot(self):
        sim = DifferentialDriveModel()
        state = VehicleState(0., 0., 0.)
        expected = [state.to_array()[:3]]
        for v, omega in ((.8, .4), (-.6, -.6), (0., .5), (-1., 0.)):
            state = sim.step(state, ControlCmd(v, omega), .1)
            state = sim.step(state, ControlCmd(v, omega), .1)
            expected.append(state.to_array()[:3])
        points = torch.as_tensor(np.array(expected)[None])
        actual = project_points(points, .2, 2., 1.)
        torch.testing.assert_close(actual, points, atol=1e-12, rtol=0)

    def test_bounds_and_first_stop_stay_valid_through_backward(self):
        points = torch.tensor([[[19., .9, .3], [25., 0., 1.], [-20., 6., 2.]]], requires_grad=True)
        logits = torch.tensor([[-3., 2., -1.]])
        result = project_prediction(TrajectoryPrediction(points, logits), .2, (2., 1.))
        self.assertIs(result.stop_logits, logits)
        torch.testing.assert_close(result.points[:, 0], torch.zeros(1, 3))
        change = result.points.diff(dim=1)
        self.assertTrue(torch.all(change[..., :2].norm(dim=-1) <= .4 + 1e-6))
        self.assertTrue(torch.all(change[..., 2].abs() <= .2 + 1e-6))
        result.points.square().sum().backward()
        self.assertTrue(torch.isfinite(points.grad).all())
        # 输出前缀不取决于停止点后的提议。
        torch.testing.assert_close(result.points[:, :2], project_points(points[:, :2], .2, 2., 1.))


if __name__ == "__main__":
    unittest.main()
