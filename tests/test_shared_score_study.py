"""冻结轨迹下评分汇聚、排序损失与独立检查点的行为边界。"""

from pathlib import Path
import tempfile
import unittest

import torch

from model.shared_planner import CandidatePrediction, SharedNeuralPlanner
from model.shared_planner_scoring import (ScoringSharedNeuralPlanner, native_prefix_mask,
    load_scoring_planner, save_scoring_planner)
from training.shared_score_objective import candidate_ranking_loss
from training.shared_planner_data import trajectory_fingerprint
from experiments.shared_failure_analysis import explain_candidate
from experiments.shared_score_study import development_qualifies
from interfaces import GoalPose,VehicleState
from runtime import TerminalChecker
from types import SimpleNamespace
from model.shared_decoder import decode_independent_heads
from training.shared_stop_features import frozen_hidden,stop_logits_from_hidden,coordinate_fingerprint
from training.shared_stop_repair import stop_objective
from experiments.shared_score_validation import fresh_panel,SCHEMA,accept
from unittest.mock import patch
from training.reporting import atomic_write_json
from experiments.shared_planner_bank import bank_samples
from training.shared_planner_data import parent_partition


class ScoreStudyTests(unittest.TestCase):
    def model(self, pooling="native_prefix"):
        return ScoringSharedNeuralPlanner(pooling=pooling, head_names=["position", "continued"],
            hidden_dim=16, base_channels=4, attention_heads=4, max_horizon=4)

    def test_native_mask_includes_first_stop_and_uses_float32_sigmoid(self):
        logits = torch.tensor([[[-1e-8, -10., -10., -10.], [-10., -10., 10., 10.]]])
        torch.testing.assert_close(native_prefix_mask(logits), torch.tensor([[[1., 0., 0., 0.], [1., 1., 1., 0.]]]))
        torch.testing.assert_close(native_prefix_mask(torch.full_like(logits, -10.)), torch.ones_like(logits))

    def test_native_pool_cannot_read_unemitted_suffix(self):
        torch.manual_seed(3)
        model = self.model()
        context, points = torch.randn(1, 16), torch.randn(1, 2, 4, 3)
        stops = torch.tensor([[[-10., 10., 10., 10.], [-10., 10., 10., 10.]]])
        before = model.score_candidates(context, points, stops)
        changed = points.clone(); changed[:, :, 2:] += 10000.
        torch.testing.assert_close(before, model.score_candidates(context, changed, stops), atol=0, rtol=0)
        changed = points.clone(); changed[:, :, 1, 0] += 50.
        self.assertGreater(float((before - model.score_candidates(context, changed, stops)).abs().max().detach()), 1e-6)

    def test_legacy_scores_and_trajectory_identity_are_preserved(self):
        model = self.model("legacy")
        original = SharedNeuralPlanner(**model.model_config)
        original.load_state_dict(model.state_dict())
        context, points, stops = torch.randn(2, 16), torch.randn(2, 2, 4, 3), torch.randn(2, 2, 4)
        torch.testing.assert_close(model.score_candidates(context, points, stops), original.score_candidates(context, points, stops), atol=0, rtol=0)
        self.assertEqual(trajectory_fingerprint(model), trajectory_fingerprint(original))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"candidate.pt"
            save_scoring_planner(path, model, provenance={"score_gate_passed": False})
            restored = load_scoring_planner(path)
            self.assertEqual(restored.pooling, "legacy")
            self.assertEqual(trajectory_fingerprint(restored), trajectory_fingerprint(model))
            with self.assertRaises(FileExistsError):
                save_scoring_planner(path, model, provenance={})

    def test_ranking_pushes_arrival_above_timeout_and_collision(self):
        logits = torch.zeros(1, 3, 2, requires_grad=True)
        prediction = CandidatePrediction(torch.zeros(1, 3, 4, 3), torch.zeros(1, 3, 4), logits)
        outcomes = torch.tensor([[[1., 0.], [0., 0.], [0., 1.]]])
        loss = candidate_ranking_loss(prediction, {"outcomes": outcomes})
        loss.backward()
        self.assertLess(float(logits.grad[0, 0, 0]), 0.)
        self.assertGreater(float(logits.grad[0, 2, 0]), 0.)
        self.assertGreater(float(logits.grad[0, 0, 1]), 0.)
        self.assertLess(float(logits.grad[0, 2, 1]), 0.)

    def test_equal_outcomes_have_no_ranking_pressure(self):
        logits = torch.zeros(2, 2, 2, requires_grad=True)
        prediction = CandidatePrediction(torch.zeros(2, 2, 4, 3), torch.zeros(2, 2, 4), logits)
        loss = candidate_ranking_loss(prediction, {"outcomes": torch.zeros_like(logits)})
        loss.backward()
        self.assertEqual(float(loss.detach()), 0.)
        self.assertEqual(float(logits.grad.abs().sum()), 0.)

    def test_development_requires_top1_improvement_and_hard_scene_retention(self):
        base=dict(loss=.7,selected_arrivals=21,selected_collisions=4,
            by_scene={"S8_weigh_station":dict(selected_arrivals=5,selected_collisions=0)})
        candidate=base|dict(loss=.4)
        self.assertFalse(development_qualifies(candidate,base))
        candidate=candidate|dict(selected_arrivals=23,selected_collisions=2)
        self.assertTrue(development_qualifies(candidate,base))
        candidate["by_scene"]={"S8_weigh_station":dict(selected_arrivals=4,selected_collisions=0)}
        self.assertFalse(development_qualifies(candidate,base))

    def test_failure_diagnostic_distinguishes_stop_and_initial_geometry(self):
        raw=torch.tensor([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]]).numpy()
        checker=SimpleNamespace(pose_free=lambda *a:True,swept_segment_free=lambda *a:True)
        evidence=dict(states=torch.zeros(1,5).numpy(),success=False,collision=False,margin_steps=0)
        args=(VehicleState(0.,0.,0.),GoalPose(1.,0.,0.),checker,TerminalChecker())
        before=explain_candidate(raw,1,*args,reference_safe=True,terminal_supported=False,evidence=evidence)
        self.assertIn("native_stop_before_existing_safe_goal",before["reasons"])
        after=explain_candidate(raw,3,*args,reference_safe=True,terminal_supported=False,evidence=evidence)
        self.assertIn("native_stop_after_existing_safe_goal",after["reasons"])
        checker.pose_free=lambda *a:False
        bad=explain_candidate(raw,1,*args,reference_safe=False,terminal_supported=False,evidence=evidence)
        self.assertIn("initial_margin_not_satisfied",bad["reasons"])
        self.assertNotIn("unsafe_prefix_to_goal",bad["reasons"])

    def test_stop_features_match_native_decoder_and_only_stop_identity_changes(self):
        model=self.model();context=torch.randn(1,16)
        with torch.no_grad():points,stops=decode_independent_heads(model.trajectory_heads,context)
        sample=dict(student_context=context[0].numpy(),student_points=points[0].numpy(),student_stop_logits=stops[0].numpy())
        hidden=frozen_hidden(model,sample)
        torch.testing.assert_close(stop_logits_from_hidden(model,hidden[None],native=True),stops,atol=0,rtol=0)
        coordinates=coordinate_fingerprint(model);trajectory=trajectory_fingerprint(model)
        with torch.no_grad():model.trajectory_heads[0].stop_head.bias.add_(.1)
        self.assertEqual(coordinates,coordinate_fingerprint(model))
        self.assertNotEqual(trajectory,trajectory_fingerprint(model))

    def test_accepted_stop_anchor_has_zero_pressure_at_original_logits(self):
        logits=torch.zeros(1,2,4,requires_grad=True)
        loss=stop_objective(logits,logits.detach(),torch.full((1,2),-1),torch.ones(1,2,dtype=torch.bool))
        loss.backward();self.assertEqual(float(logits.grad.abs().sum()),0.)

    def test_fresh_panel_is_disjoint_stratified_and_excludes_pilots(self):
        scenes=["S1_lot","S2_lot","S3_bay","S4_dump","S5_crusher","S6_loading","S8_scale"]
        metadata=[dict(task_id=f"{scene}-{i}",scene_name=scene) for scene in scenes for i in range(100)]
        blocked=[r["task_id"] for r in metadata[::17]]
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);atomic_write_json(root/"plan.json",dict(parent_ids=blocked))
            with patch("experiments.shared_score_validation.read_training_tasks",return_value=(metadata,None,None)):
                panel=fresh_panel(root)
            self.assertEqual(len(panel["indices"]),21)
            self.assertFalse(set(panel["indices"]) & set(panel["pilot_indices"]))
            self.assertFalse(set(panel["parent_ids"]) & set(blocked))
            for scene in scenes:self.assertEqual(sum(metadata[i]["scene_name"]==scene for i in panel["indices"]),3)
            self.assertTrue(all(parent_partition(p)=="holdout" for p in panel["parent_ids"]))

    def test_independent_bank_cannot_be_passed_to_training_reader(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            atomic_write_json(root/"plan.json",dict(schema=SCHEMA,scope="independent_validation"))
            atomic_write_json(root/"report.json",dict(status="completed"))
            with self.assertRaisesRegex(ValueError,"train"):
                bank_samples(root)

    def test_independent_preflight_cannot_promote_model(self):
        with patch("experiments.shared_score_validation.read_independent",return_value=({"preflight":True},[])), \
             patch("experiments.shared_score_validation.ablation.paired.read",return_value={"status":"verified"}):
            with self.assertRaisesRegex(ValueError,"预检不能晋级"):
                accept(Path("unused"))


if __name__ == "__main__":
    unittest.main()
