"""独立训练银行、任务分组及坐标/评分隔离契约。"""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from model.shared_planner import SharedNeuralPlanner
from training.shared_planner_data import (configure_trainable, coordinate_loss, parent_partition,
    require_training_coverage, trajectory_fingerprint, validate_sample)
from training.shared_planner_fit import checked_bank, scoring_prediction
from training.reporting import atomic_write_json


class SharedTrainingTests(unittest.TestCase):
    def test_panel_stratifies_parent_partitions_before_collection(self):
        from experiments.shared_planner_bank import training_panel
        metadata = [dict(task_id=f"{scene}-{i}", scene_name=scene)
                    for scene in ("S1_parking_lot", "S4_dump_area", "S8_weigh_station") for i in range(100)]
        metadata.append(dict(task_id="recovery", scene_name="S8_weigh_station", recovery=True))
        indices = training_panel(metadata, 16)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual(indices, training_panel(metadata, 16))
        for scene in ("S1_parking_lot", "S4_dump_area", "S8_weigh_station"):
            parents = [metadata[i]["task_id"] for i in indices if metadata[i]["scene_name"] == scene]
            self.assertEqual(len(parents), 16)
            self.assertEqual(sum(parent_partition(p) == "holdout" for p in parents), 3)
        self.assertNotIn(len(metadata) - 1, indices)

    def test_panel_rejects_missing_partition_before_expensive_collection(self):
        from experiments.shared_planner_bank import training_panel
        metadata = [dict(task_id=f"fit-{i}", scene_name="S8_weigh_station") for i in range(100)
                    if parent_partition(f"fit-{i}") == "fit"]
        with self.assertRaisesRegex(ValueError, "holdout"):
            training_panel(metadata, 16)

    def sample(self):
        return dict(sample_id="train-1/t0", parent_id="train-1", partition=parent_partition("train-1"),
                    bev=np.zeros((5, 8, 8), np.float32), goal=np.zeros(3), state=np.zeros(2),
                    points=np.zeros((2, 4, 3)), mask=np.array([[1, 1, 0, 0], [1, 1, 1, 0]]),
                    source_points=np.zeros((2, 4, 3)), source_mask=np.array([[1, 1, 0, 0], [1, 1, 1, 0]]),
                    target_policy="native",
                    outcomes=np.array([[1, 0], [0, 1]]), eligible=np.array([True, False]),
                    margin_steps=np.array([0, 1]), reference_safe=np.array([True, False]),
                    terminal_supported=np.array([True, False]))

    def model(self):
        return SharedNeuralPlanner(head_names=["position", "continued"], max_horizon=4,
                                   hidden_dim=16, base_channels=4, attention_heads=4)

    def test_rejects_development_parents_and_mask_holes(self):
        row = self.sample()
        validate_sample(row, head_names=["position", "continued"], max_horizon=4)
        with self.assertRaisesRegex(ValueError, "评测父任务"):
            validate_sample(row, head_names=["position", "continued"], max_horizon=4, forbidden_ids=["train-1"])
        row["mask"][0] = [1, 0, 1, 0]
        with self.assertRaisesRegex(ValueError, "空洞"):
            validate_sample(row, head_names=["position", "continued"], max_horizon=4)

    def test_collision_or_margin_cannot_be_positive(self):
        for field, value in (("margin_steps", 1), ("reference_safe", False), ("terminal_supported", False)):
            row = self.sample()
            row[field][0] = value
            with self.assertRaisesRegex(ValueError, "安全正轨迹"):
                validate_sample(row, head_names=["position", "continued"], max_horizon=4)

    def test_offline_prefix_cannot_modify_points_or_crop_student(self):
        row = self.sample()
        row["target_policy"] = "goal_prefix"
        row["mask"][0] = [1, 0, 0, 0]
        validate_sample(row, head_names=["position", "continued"], max_horizon=4, kind="teacher")
        with self.assertRaisesRegex(ValueError, "学生候选禁止"):
            validate_sample(row, head_names=["position", "continued"], max_horizon=4, kind="student")
        row["points"][0, 0, 0] = .01
        with self.assertRaisesRegex(ValueError, "改变了原神经点值"):
            validate_sample(row, head_names=["position", "continued"], max_horizon=4, kind="teacher")

    def test_scoring_changes_do_not_change_trajectory_identity(self):
        model = self.model()
        initial = trajectory_fingerprint(model)
        with torch.no_grad():
            model.scorer[-1].bias.add_(1.)
        self.assertEqual(initial, trajectory_fingerprint(model))
        with torch.no_grad():
            model.trajectory_heads[0].point_head.bias.add_(1.)
        self.assertNotEqual(initial, trajectory_fingerprint(model))

    def test_phase_parameters_are_disjoint(self):
        model = self.model()
        configure_trainable(model, "coordinates")
        coordinates = {name for name, p in model.named_parameters() if p.requires_grad}
        configure_trainable(model, "score")
        score = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertFalse(coordinates & score)
        self.assertEqual(coordinates | score, {name for name, _ in model.named_parameters()})
        self.assertTrue(any(name.startswith("enc1.") for name in coordinates))
        self.assertTrue(all(name.startswith(("scorer.", "candidate_encoder.", "head_embedding.")) for name in score))

    def test_coordinate_loss_has_no_gradient_on_unqualified_head(self):
        from model.shared_planner import CandidatePrediction
        points = torch.zeros((1, 2, 4, 3), requires_grad=True)
        stops = torch.zeros((1, 2, 4), requires_grad=True)
        prediction = CandidatePrediction(points, stops, torch.zeros((1, 2, 2)))
        batch = dict(points=torch.ones_like(points), mask=torch.ones((1, 2, 4)),
                     eligible=torch.tensor([[1., 0.]]))
        loss = coordinate_loss(prediction, batch)
        loss.backward()
        self.assertGreater(float(points.grad[:, 0].abs().sum()), 0.)
        self.assertEqual(float(points.grad[:, 1].abs().sum()), 0.)
        self.assertEqual(float(stops.grad[:, 1].abs().sum()), 0.)

    def test_one_parent_repeated_many_times_does_not_meet_coverage(self):
        rows = [deepcopy(self.sample()) for _ in range(100)]
        with self.assertRaisesRegex(ValueError, "父任务不足"):
            require_training_coverage(rows, ["position", "continued"], phase="coordinates")

    def test_teacher_outcomes_cannot_train_student_score(self):
        from experiments.shared_planner_ablation import short
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("plan.json", "report.json"):
                (root / name).write_text("{}", encoding="utf-8")
            atomic_write_json(root / "independent-review.json", dict(status="verified",
                plan_sha256=short.sha256(root / "plan.json"), report_sha256=short.sha256(root / "report.json")))
            with patch("training.shared_planner_fit.bank_samples", return_value=(dict(kind="teacher"), [])):
                with self.assertRaisesRegex(ValueError, "监督来源"):
                    checked_bank(root, "score", "unused.pt")

    def test_easy_scene_totals_cannot_hide_missing_s8_supervision(self):
        rows = []
        for partition, easy_count in (("fit", 8), ("holdout", 2)):
            for i in range(easy_count + 2):
                row = self.sample()
                row.update(parent_id=f"{partition}-{i}", partition=partition,
                           scene_name="S1_parking_lot" if i < easy_count else "S8_weigh_station")
                row["eligible"] = np.array([i < easy_count, i < easy_count])
                rows.append(row)
        with self.assertRaisesRegex(ValueError, "S8_weigh_station"):
            require_training_coverage(rows, ["position", "continued"], phase="coordinates")

    def test_student_score_cache_must_match_executed_prefix_and_stop(self):
        row = self.sample()
        row.update(student_context=np.zeros(16), student_points=np.zeros((2, 4, 3)),
                   student_stop_logits=np.array([[-10., 10., 10., 10.], [-10., -10., 10., 10.]]))
        kwargs = dict(head_names=["position", "continued"], max_horizon=4, kind="student", hidden_dim=16)
        validate_sample(row, **kwargs)
        row["student_points"][0, 0, 0] = 1.
        with self.assertRaisesRegex(ValueError, "缓存候选"):
            validate_sample(row, **kwargs)
        row["student_points"][0, 0, 0] = 0.
        row["student_stop_logits"][0, 0] = 10.
        with self.assertRaisesRegex(ValueError, "停止点"):
            validate_sample(row, **kwargs)

    def test_cache_stop_check_uses_native_sigmoid_rounding(self):
        row = self.sample()
        row["mask"][0] = [1., 0., 0., 0.]
        row["source_mask"][0] = [1., 0., 0., 0.]
        row.update(student_context=np.zeros(16), student_points=np.zeros((2, 4, 3)),
                   student_stop_logits=np.array([[-1e-8, 10., 10., 10.], [-10., -10., 10., 10.]], np.float32))
        self.assertEqual(float(torch.tensor(-1e-8).sigmoid()), .5)
        validate_sample(row, head_names=["position", "continued"], max_horizon=4, kind="student", hidden_dim=16)

    def test_score_training_uses_cached_student_paths_without_reencoding(self):
        model = self.model()
        parameters = configure_trainable(model, "score")
        initial = trajectory_fingerprint(model)
        batch = dict(student_context=torch.randn(2, 16), student_points=torch.randn(2, 2, 4, 3),
                     student_stop_logits=torch.randn(2, 2, 4))
        with patch.object(model, "_context", side_effect=AssertionError("评分阶段不重新编码/改轨迹")):
            prediction = scoring_prediction(model, batch)
        prediction.outcome_logits.square().mean().backward()
        with torch.no_grad():
            for parameter in parameters:
                parameter.add_(-.01 * parameter.grad)
        self.assertEqual(initial, trajectory_fingerprint(model))
        self.assertTrue(all(parameter.grad is None for name, parameter in model.named_parameters()
                            if name.startswith(("enc1.", "trajectory_heads."))))


if __name__ == "__main__":
    unittest.main()
