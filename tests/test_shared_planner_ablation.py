"""冻结选轨语义、删臂映射、无搜索感知工厂与严格门槛。"""

from contextlib import ExitStack
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments import shared_planner_ablation as study
from experiments.portfolio_mpc_handoff import NominalPreviewSource
from interfaces import GoalPose, VehicleState


class AblationTests(unittest.TestCase):
    def exercise(self, cls, names, scores):
        paths = list(names)
        mpc = SimpleNamespace(nominal_preview=False, _progress_traj="previous",
                              observe=lambda *args: None)
        pipeline = SimpleNamespace(capture_bev=lambda *args: SimpleNamespace(resolution=.25))
        budget = SimpleNamespace(check=lambda: None)
        vehicle = SimpleNamespace(length=6., width=3.)
        args = (pipeline, paths)
        if cls is study.AblationSource:
            source = cls(*args, names, budget, mpc, (None, None, None), vehicle)
        else:
            source = cls(*args, budget, mpc, (None, None, None), vehicle,
                         trigger=.65, gap=.35, capture=False)
        source.begin(VehicleState(0., 0., 0.), GoalPose(5., 0., 0.))

        def features(_returns, _poses, _goal, path, *_size):
            row = np.zeros(13)
            row[0], row[8], row[9] = scores[path], 1., 1.
            return row

        with ExitStack() as stack:
            stack.enter_context(patch.object(study.short, "predict_global", side_effect=lambda model, *args: model))
            stack.enter_context(patch.object(study.short, "preview_candidate", return_value=np.zeros((11, 3))))
            stack.enter_context(patch.object(study.short, "risk_features", side_effect=features))
            stack.enter_context(patch.object(study.short, "occupied_in_world", return_value=[]))
            stack.enter_context(patch.object(study.short, "probabilities", side_effect=lambda *args: args[-1][:, 0]))
            stack.enter_context(patch.object(study, "preview_retained", return_value=np.zeros((11, 3))))
            stack.enter_context(patch("experiments.portfolio_previous_reference.preview_retained",
                                      return_value=np.zeros((11, 3))))
            chosen, _ = source.next_trajectory(VehicleState(0., 0., 0.))
        self.assertFalse(mpc.nominal_preview)
        return chosen, dict(source.counts)

    def test_full_source_matches_frozen_policy_in_switch_parent_and_previous_branches(self):
        for overrides in ({"no_position": .05}, {"position": .1}, {"previous": .05}):
            scores = dict.fromkeys((*study.ARM_NAMES, "previous"), .9) | overrides
            expected = self.exercise(NominalPreviewSource, study.ARM_NAMES, scores)
            actual = self.exercise(study.AblationSource, study.ARM_NAMES, scores)
            self.assertEqual(actual, expected)

    def test_removed_candidate_is_never_inferred_or_selected(self):
        scores = dict.fromkeys((*study.ARM_NAMES, "previous"), .9) | {"reflection": .0, "continued": .1}
        names = study.VARIANTS["drop-reflection"]
        chosen, counts = self.exercise(study.AblationSource, names, scores)
        self.assertEqual((chosen, counts), ("continued", {"continued": 1}))

    def test_sensor_factory_never_constructs_unused_search_planner(self):
        config = dict(target_channel="image", height_mode="semantic", camera_projection="per_view_v2")
        pipeline = object()
        with (patch("dataset.components.HybridAStarPlanner", side_effect=AssertionError("禁止构造搜索器")),
              patch.object(study, "_build_sensor_pipeline", return_value=pipeline) as build,
              patch.object(study, "assert_pipeline_matches_contract")):
            self.assertEqual(study.sensor_components("task", "vehicle", model_config=config), (None, pipeline))
            build.assert_called_once_with("task", "vehicle", geometry_target=False)
            with self.assertRaises(ValueError):
                study.sensor_components("task", "vehicle", model_config=config | {"target_channel": "geometry"})

    def test_basic_target_uses_strict_inequalities(self):
        for success, collision, expected in ((210, 29, False), (211, 30, False), (211, 29, True)):
            rows = [dict(meta=dict(dataset_index=i, scene_name="S4_test"), success=i < success,
                         collision=success <= i < success + collision, failure=None if i < success else "timeout",
                         steps=1, final_pos_err=0., final_yaw_err=0., portfolio_counts={"position": 1},
                         selection_ms=[1.], phase_ms={}, actual_mpc_ms=[1.], wall_seconds=.01)
                    for i in range(300)]
            result = study.summarize({i: row for i, row in enumerate(rows)}, rows, list(range(300)))
            self.assertEqual(result["joint_target_met"], expected)

    def test_pruning_never_combines_independent_deletions(self):
        def reviewed(path):
            variant = path.name
            count = len(study.VARIANTS[variant])
            lost = [1] if variant == "position-only" else []
            return (dict(formal=True, variant=variant, arm_names=list(study.VARIANTS[variant])),
                    dict(comparison=dict(success=282 - len(lost), collision=18 + len(lost),
                                         lost=lost, gained=[], by_scene={}),
                         latency=dict(mean_ms=float(count)), model_size={}))

        with tempfile.TemporaryDirectory() as directory, patch.object(study, "audit", side_effect=reviewed):
            result = study.pruning_review(directory)
        self.assertEqual(len(result["approved_arm_names"]), 4)
        self.assertTrue(result["independent_deletions_are_not_joint_evidence"])

    def test_short_panels_cannot_pass_as_formal_pruning_evidence(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(study, "audit", return_value=(
                dict(formal=False, variant="full", arm_names=list(study.ARM_NAMES)), {})):
            with self.assertRaisesRegex(ValueError, "完整300"):
                study.pruning_review(directory)


if __name__ == "__main__":
    unittest.main()
