import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.exploration_store import ExplorationBudget, ExplorationStore, exploration_lock
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.portfolio_risk_features import preview_candidate
from experiments.reflected_prediction import ReflectedPredictor
from interfaces import BEVTensor, GoalPose, Trajectory, VehicleState
from model.prediction import TrajectoryPrediction


class DirectionalModel:
    camera_projection = "per_view_v2"
    target_channel = "image"
    stop_threshold = .5
    max_horizon = 3
    dt = .2

    def forward_with_stop(self, features, goals, dynamics):
        # 有重现的左右偏置，且y/角度随镜像输入改变。
        occupancy = features[:, 0, 0, -1] - features[:, 0, 0, 0]
        x = torch.arange(3.).expand(len(features), -1)
        y = (goals[:, 1] + occupancy + .5)[:, None].expand_as(x)
        yaw = (goals[:, 2] + dynamics[:, 1] + .2)[:, None].expand_as(x)
        logits = torch.tensor([-4., 3., -4.]).expand(len(features), -1)
        return TrajectoryPrediction(torch.stack((x, y, yaw), dim=-1), logits)


class TestCandidatePortfolio(unittest.TestCase):
    def test_preview_does_not_consume_real_controller_randomness(self):
        first = FutureReferenceMPC(seed=72)
        second = FutureReferenceMPC(seed=72)
        state = VehicleState(0., 0., 0.)
        path = Trajectory(np.column_stack((np.arange(20) * .1, np.zeros((20, 2)))), .1)
        preview = preview_candidate(first, state, path)
        self.assertEqual(len(preview), 11)
        self.assertIsNone(first._progress_idx)
        self.assertEqual(first.compute(path, state), second.compute(path, state))

    def test_reflection_inverts_goal_omega_and_bev_columns(self):
        data = np.zeros((1, 4, 4), dtype=np.float32)
        data[0, 0, -1] = 1
        bev = BEVTensor(data, 1., (2., 2., 2., 2.), ["occupancy"], "per_view_v2")
        reverse = BEVTensor(data[:, :, ::-1].copy(), 1., (2., 2., 2., 2.),
                            ["occupancy"], "per_view_v2")
        predictor = ReflectedPredictor(DirectionalModel())
        a = predictor.predict(bev, GoalPose(2., .2, .1), VehicleState(3., 4., 0., .5, .3))
        b = predictor.predict(reverse, GoalPose(2., -.2, -.1), VehicleState(3., 4., 0., .5, -.3))
        self.assertEqual(a.horizon, 2)
        np.testing.assert_allclose(a.points[:, 1], 1.2, atol=1e-6)
        np.testing.assert_allclose(a.points[:, 2], .4, atol=1e-6)
        np.testing.assert_allclose(b.points, a.points * [1, -1, -1], atol=1e-6)

    def test_interrupt_resume_skips_only_verified_units(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            with exploration_lock(root):
                initial = ExplorationStore(root, lambda: None, ExplorationBudget(10))
                initial.execute("done", lambda _: {"score": 1})

                def stop(attempt):
                    (attempt / "incomplete.txt").write_text("partial")
                    raise KeyboardInterrupt

                with self.assertRaises(KeyboardInterrupt):
                    initial.execute("pending", stop)
            self.assertFalse((root / "run.lock").exists())
            with exploration_lock(root):
                resumed = ExplorationStore(root, lambda: None, ExplorationBudget(10))

                def no_replay(_):
                    self.fail("已完成单元被重复执行")

                self.assertEqual(resumed.execute("done", no_replay)[0], {"score": 1})
                self.assertEqual(resumed.execute("pending", lambda _: {"score": 2})[0], {"score": 2})
                self.assertEqual(len(list((root / "units/pending").glob("attempt-*"))), 2)


if __name__ == "__main__":
    unittest.main()
