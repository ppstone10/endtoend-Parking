"""离线前缀标注不能搜索新路、改点或跳过危险前缀。"""

from types import SimpleNamespace
import unittest

import numpy as np

from experiments.shared_planner_labels import goal_prefix_label
from interfaces import GoalPose, Trajectory, VehicleState
from runtime import TerminalChecker


class SharedLabelTests(unittest.TestCase):
    def test_only_existing_neural_prefix_is_returned(self):
        raw = np.array([[0., 0., 0.], [.75, 0., 0.], [1., 0., 0.], [1.2, 0., 0.], [2., 0., 0.]], np.float32)
        path = Trajectory(raw.copy(), .2)
        checker = SimpleNamespace(pose_free=lambda *args: True, swept_segment_free=lambda *args: True)
        prefix = goal_prefix_label(path, VehicleState(0., 0., 0.), GoalPose(1., 0., 0.), checker, TerminalChecker(.3, .2))
        np.testing.assert_array_equal(prefix.points, raw[:3])
        np.testing.assert_array_equal(path.points, raw)
        self.assertEqual(prefix.dt, .2)

    def test_danger_before_goal_is_not_skipped(self):
        path = Trajectory(np.array([[0., 0., 0.], [1., 0., 0.]], np.float32), .2)
        checker = SimpleNamespace(pose_free=lambda *args: True,
                                  swept_segment_free=lambda a, b: b[0] < .5)
        self.assertIsNone(goal_prefix_label(path, VehicleState(0., 0., 0.), GoalPose(1., 0., 0.), checker, TerminalChecker()))


if __name__ == "__main__":
    unittest.main()
