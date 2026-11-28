"""学生适配必须保留公开网络点值，离线保持执行不重复消费首帧。"""

from collections import Counter
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.shared_planner_execution import HeldCandidateSource, student_candidates
from experiments.shared_planner_evaluation import run
from interfaces import BEVTensor, GoalPose, Trajectory, VehicleState
from model.shared_planner import SharedNeuralPlanner, save_shared_planner


class SharedExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def model(self):
        return SharedNeuralPlanner(head_names=["position", "continued"], max_horizon=4,
            hidden_dim=16, base_channels=4, attention_heads=4)

    def bev(self):
        return BEVTensor(np.zeros((5, 8, 8), np.float32), .25, (1., 1., 1., 1.),
                         ["occupancy", "height", "density", "target", "vehicle"], "per_view_v2")

    def test_student_export_matches_public_predict_and_only_encodes_once(self):
        model, bev = self.model().eval(), self.bev()
        goal, state = GoalPose(2., 1., .5), VehicleState(0., 0., .3)
        with patch.object(model, "_context", wraps=model._context) as shared:
            candidates, chosen, _ = student_candidates(model, bev, goal, state)
        self.assertEqual(shared.call_count, 1)
        expected = model.predict(bev, goal, state)
        np.testing.assert_array_equal(candidates[chosen].points, expected.points)
        self.assertEqual(candidates[chosen].dt, expected.dt)

    def test_offline_cache_is_from_same_single_forward_and_reproduces_scores(self):
        model, bev = self.model().eval(), self.bev()
        with patch.object(model, "_context", wraps=model._context) as shared:
            candidates, chosen, utility, cache = student_candidates(model, bev, GoalPose(2., 0., 0.),
                VehicleState(0., 0., 0.), with_cache=True)
        self.assertEqual(shared.call_count, 1)
        logits = model.score_candidates(torch.from_numpy(cache["student_context"])[None],
            torch.from_numpy(cache["student_points"])[None], torch.from_numpy(cache["student_stop_logits"])[None])
        probabilities = logits.detach().sigmoid()[0]
        np.testing.assert_allclose(utility, (probabilities[:, 0] - 2 * probabilities[:, 1]).numpy(), atol=1e-7, rtol=0)
        np.testing.assert_array_equal(candidates[chosen].points,
            cache["student_points"][chosen, :candidates[chosen].horizon])

    def test_nonfinite_score_rejected_and_cache_hook_removed(self):
        model = self.model()
        with patch.object(model, "score_candidates", return_value=torch.full((1, 2, 2), float("nan"))):
            with self.assertRaisesRegex(ValueError, "非有限"):
                student_candidates(model, self.bev(), GoalPose(1., 0., 0.), VehicleState(0., 0., 0.), with_cache=True)
        self.assertEqual(len(model.context_norm._forward_hooks), 0)

    def test_held_reference_preserves_object_and_reuses_already_captured_bev(self):
        calls = Counter()
        bev = self.bev()

        def capture(*args):
            calls["capture"] += 1
            return bev

        def observe(*args):
            calls["observe"] += 1

        pipeline = SimpleNamespace(capture_bev=capture)
        controller = SimpleNamespace(observe=observe)
        path = Trajectory(np.zeros((3, 3), np.float32), .2)
        source = HeldCandidateSource(pipeline, path, bev, SimpleNamespace(check=lambda: None),
                                     controller, SimpleNamespace(length=6., width=3.))
        source.begin(VehicleState(0., 0., 0.), GoalPose(2., 0., 0.))
        self.assertIs(source.next_trajectory(VehicleState(0., 0., 0.))[0], path)
        self.assertEqual(calls["capture"], 0)
        self.assertIs(source.next_trajectory(VehicleState(1., 0., 0.))[0], path)
        self.assertEqual(calls, Counter(capture=1, observe=2))

    def test_untrained_architecture_cannot_start_formal_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "untrained.pt"
            save_shared_planner(checkpoint, self.model(), provenance=dict(trained=False))
            with self.assertRaisesRegex(ValueError, "未训练样机"):
                run(root / "formal", checkpoint, indices=[0], seconds=60)
            self.assertFalse((root / "formal").exists())


if __name__ == "__main__":
    unittest.main()
