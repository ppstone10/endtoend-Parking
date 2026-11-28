"""共享一次编码、内部选轨与独立检查点契约。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from interfaces import BEVTensor, GoalPose, VehicleState
from model.shared_planner import SharedNeuralPlanner, load_shared_planner, save_shared_planner
from model.variants import MineParkingNetV2


class SharedPlannerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def config(self):
        return dict(head_names=["position", "continued"], max_horizon=5, dt=.2,
                    hidden_dim=16, base_channels=4, attention_heads=4,
                    spatial_encoding="sine_2d", camera_projection="per_view_v2",
                    height_mode="semantic", target_channel="image")

    def inputs(self):
        return torch.randn(2, 5, 12, 16), torch.randn(2, 3), torch.randn(2, 2)

    def test_single_encoding_all_heads_and_score_gradients(self):
        model = SharedNeuralPlanner(**self.config())
        with patch.object(model, "_context", wraps=model._context) as encode:
            prediction = model.forward_candidates(*self.inputs())
        self.assertEqual(encode.call_count, 1)
        self.assertEqual(tuple(prediction.points.shape), (2, 2, 5, 3))
        self.assertEqual(tuple(prediction.stop_logits.shape), (2, 2, 5))
        self.assertEqual(tuple(prediction.outcome_logits.shape), (2, 2, 2))
        loss = (prediction.points.square().mean() + prediction.stop_logits.square().mean()
                + prediction.outcome_logits.square().mean())
        loss.backward()
        parameters = [model.enc1[0].weight, model.scorer[-1].weight,
                      *(head.point_head.weight for head in model.trajectory_heads),
                      *(head.stop_head.weight for head in model.trajectory_heads)]
        for parameter in parameters:
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.)
        self.assertNotIn("decoder", model._modules)

    def test_selection_is_one_original_head_and_periodic_angles_are_not_averaged(self):
        model = SharedNeuralPlanner(**self.config())
        with torch.no_grad():
            for head, x in zip(model.trajectory_heads, (10., -10.)):
                head.point_head.weight.zero_()
                head.point_head.bias.copy_(torch.tensor([x, 2., 3.1]))
                head.stop_head.weight.zero_()
                head.stop_head.bias.fill_(10.)
        bev = BEVTensor(np.zeros((5, 12, 16), np.float32), .25, (1.5, 1.5, 2., 2.),
                        ["occupancy", "height", "density", "target", "vehicle"], "per_view_v2")
        with patch.object(model, "score_candidates", return_value=torch.tensor(
                [[[-10., 10.], [10., -10.]]])):
            trajectory = model.predict(bev, GoalPose(2., 0., 0.), VehicleState(0., 0., 0.))
        np.testing.assert_allclose(trajectory.points, [[-10., 2., 3.1]], rtol=1e-6)
        self.assertEqual(trajectory.dt, .2)
        # Explicitly reject geometry/legacy BEV in this research mainline.
        bev.camera_projection = "geometry_v1"
        with self.assertRaisesRegex(ValueError, "per_view_v2"):
            model.predict(bev, GoalPose(2., 0., 0.), VehicleState(0., 0., 0.))

    def test_checkpoint_roundtrip_and_no_teachers_required(self):
        config = self.config()
        model = SharedNeuralPlanner(**config).eval()
        inputs = self.inputs()
        expected = model.forward_candidates(*inputs)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "student.pt"
            save_shared_planner(path, model, provenance={"purpose": "unit-test"})
            loaded = load_shared_planner(path)
            actual = loaded.forward_candidates(*inputs)
            self.assertTrue(torch.equal(expected.points, actual.points))
            self.assertTrue(torch.equal(expected.outcome_logits, actual.outcome_logits))
            self.assertEqual(loaded.model_config, model.model_config)
            with self.assertRaises(FileExistsError):
                save_shared_planner(path, model, provenance={})
            payload = torch.load(path, weights_only=True)
            payload["schema"] = "wrong"
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "schema"):
                load_shared_planner(path)

    def test_initialization_transfers_shared_encoder_and_preserves_decoder_diversity(self):
        config = self.config()
        teacher_config = {k: v for k, v in config.items() if k != "head_names"}
        first, second = MineParkingNetV2(**teacher_config), MineParkingNetV2(**teacher_config)
        model = SharedNeuralPlanner(**config)
        model.initialize_from_teachers(first, [first, second])
        self.assertTrue(torch.equal(model.enc1[0].weight, first.enc1[0].weight))
        self.assertTrue(torch.equal(model.trajectory_heads[1].point_head.weight,
                                    second.decoder.point_head.weight))
        self.assertFalse(torch.equal(model.trajectory_heads[0].point_head.weight,
                                     model.trajectory_heads[1].point_head.weight))
        # Changing the shared representation does not reproduce the second expert.
        self.assertNotIn("teachers", model.__dict__)

    def test_duplicate_heads_or_non_sensor_contract_rejected(self):
        for extra in ({"head_names": []}, {"head_names": ["a", "a"]},
                      {"target_channel": "geometry"}, {"camera_projection": "legacy_overlay_v1"}):
            with self.assertRaises(ValueError):
                SharedNeuralPlanner(**(self.config() | extra))


if __name__ == "__main__":
    unittest.main()
