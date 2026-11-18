"""沿程监督的状态、来源隔离与等预算边界。"""
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.rollout_coverage_data import select_training_cohort, suffix_offsets, suffix_state
from experiments.rollout_coverage_execution import compare_training_results
from experiments.rollout_coverage_fit import join_samples, make_trainer, paired_update_plan
from interfaces import GoalPose, VehicleState
from model import build_model
from training.trainer import TrainerConfig


class TestRolloutCoverage(unittest.TestCase):
    def test_suffix_motion_preserves_forward_reverse_and_wraps_pivot(self):
        initial = VehicleState(0., 0., 0., .12, .03)
        forward = np.array([[0., 0., 0.], [.1, 0., 0.]])
        self.assertAlmostEqual(suffix_state(forward, initial, 1, .2).v, .5)
        reverse = np.array([[0., 0., 0.], [-.1, 0., 0.]])
        self.assertAlmostEqual(suffix_state(reverse, initial, 1, .2).v, -.5)
        pivot = np.array([[0., 0., np.pi-.01], [0., 0., -np.pi+.01]])
        state = suffix_state(pivot, initial, 1, .2)
        self.assertAlmostEqual(state.v, 0.)
        self.assertAlmostEqual(state.omega, .1)
        np.testing.assert_array_equal(suffix_state(forward, initial, 0, .2).to_array(), initial.to_array())
        with self.assertRaises(ValueError):
            suffix_state(forward, initial, 1, 0.)

    def test_offsets_cover_progress_without_including_reached_states(self):
        points = np.column_stack((np.linspace(0, 2, 21), np.zeros((21, 2))))
        offsets = suffix_offsets(points, GoalPose(2., 0., 0.), .2, .1)
        self.assertEqual(len(offsets), 8)
        self.assertEqual(len(set(offsets)), 8)
        self.assertEqual(offsets[0], 0)
        self.assertTrue(all(2-points[i, 0] >= .2 for i in offsets))

    def test_cohort_excludes_evaluation_parents_including_recovery_duplicates(self):
        names = ["S1_parking_lot", "S2_diagonal_lot", "S3_maintenance", "S4_dump_area",
                 "S5_crusher", "S6_loading_face", "S8_weigh_station"]
        meta = [dict(scene_name=name, task_id=f"{name}-{i}") for name in names for i in range(12)]
        meta.extend([dict(meta[8], recovery={"rollout_step": 10}),
                     dict(meta[0], recovery={"rollout_step": 20})])
        cohort = select_training_cohort(meta)
        evaluation_ids = {meta[i]["task_id"] for i in cohort["evaluation"]}
        self.assertEqual(len(cohort["sources"]), 8)
        self.assertEqual(len(cohort["evaluation"]), 18)
        self.assertFalse(evaluation_ids & {meta[i]["task_id"] for i in cohort["sources"] + cohort["replay"]})

    def test_paired_plan_and_batch_have_identical_draws_and_no_mixed_fields(self):
        self.assertEqual(paired_update_plan(64, 66), paired_update_plan(64, 66))
        plan = np.array(paired_update_plan(64, 66))
        self.assertEqual(plan.shape, (120, 2))
        self.assertTrue(np.all(plan >= 0) and np.all(plan[:, 0] < 64) and np.all(plan[:, 1] < 66))
        result = join_samples((torch.ones(1, 3),), (torch.zeros(1, 3),))[0]
        self.assertEqual(tuple(result.shape), (2, 3))
        self.assertEqual(result[0].sum().item(), 3)
        self.assertEqual(result[1].sum().item(), 0)

    def test_gate_requires_both_comparisons_and_exposes_regressions(self):
        def row(index, success):
            return dict(index=index, scene="S8_weigh_station", success=success, collision=not success)
        baseline = [row(1, True), row(2, False)]
        improved = [row(1, True), row(2, True)]
        report = compare_training_results(baseline, baseline, improved)
        self.assertTrue(report["allows_next_review"])
        self.assertFalse(report["qualified_for_deployment"])
        report = compare_training_results(baseline, improved, improved)
        self.assertFalse(report["allows_next_review"])
        report = compare_training_results(baseline, baseline, [row(1, False), row(2, True)])
        self.assertEqual(report["coverage"]["lost"], [1])
        self.assertFalse(report["allows_next_review"])

    def test_continuation_accepts_parent_early_stopping_and_resets_optimizer(self):
        config = dict(max_horizon=8, hidden_dim=16, base_channels=4, attention_heads=4)
        model = build_model("net-v2", config)
        original = TrainerConfig(epochs=20, early_stopping_start_epoch=10)
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "parent.pt"
            torch.save(dict(schema_version=1, model_name="net-v2", model_config=config,
                       model_state=model.state_dict(), trainer_config=asdict(original)), checkpoint)
            trainer = make_trainer(checkpoint, Path(directory) / "trial")
            self.assertEqual(trainer.config.epochs, 1)
            self.assertEqual(trainer.config.early_stopping_start_epoch, 0)
            self.assertEqual(trainer.config.teacher_forcing_ratio(20), .2)
            self.assertEqual(len(trainer.optimizer.state), 0)
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, trainer.model.state_dict()[name]))


if __name__ == "__main__":
    unittest.main()
