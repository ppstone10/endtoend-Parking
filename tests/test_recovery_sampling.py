"""默认恢复平衡不得清空后部场景或碰撞回溯来源。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from dataset.recovery_sampling import select_stratified_recoveries
from scripts.balance_recovery_dataset import balance
from scripts.rebuild_recovery_coverage import reconstruction_parent
from scripts.train_recovery_sampling import CONFIGS, launch, validate_pair
from training.config import load_training_run_config


def row(scene, maneuver, index, trigger="stride"):
    return dict(task_id=f"{scene}-{maneuver}-{index}", scene_name=scene,
        difficulty=dict(maneuver=maneuver), recovery=dict(source_task_id=f"{scene}-{maneuver}-{index}",
        source_dataset_index=index, rollout_step=index, trigger=trigger))


def fixture():
    return ([dict(task_id="original", scene_name="A", difficulty=dict(maneuver="forward"))]
            + [row("A", "reverse", i) for i in range(3)]
            + [row("A", "forward", i) for i in range(8)]
            + [row("Z", "forward", 100+i, "collision_backtrack") for i in range(2)])


def write_archive(path, metadata):
    n = len(metadata)
    np.savez_compressed(path, schema_version=np.array(2),
        bev_meta=np.array(json.dumps(dict(resolution=.25, extent=[.25]*4,
            channels=["occupancy"], shape=[1, 2, 2]))),
        task_meta=np.array([json.dumps(item) for item in metadata]),
        bevs=np.arange(n*4, dtype=np.float32).reshape(n, 1, 2, 2),
        goals=np.zeros((n, 3)), states=np.zeros((n, 5)),
        trajs=np.zeros((n, 2, 3)), masks=np.ones((n, 2)), dt=np.array([.2]))


class TestRecoverySampling(unittest.TestCase):
    def test_training_launcher_rejects_incomplete_or_changed_preflight_without_running(self):
        with TemporaryDirectory() as directory:
            report = Path(directory) / "preflight.json"
            value = dict(kind="recovery_sampling_ab_preflight", status="ready_for_user_training", files={})
            report.write_text(json.dumps(value), encoding="utf-8")
            with patch("scripts.train_recovery_sampling.run_training") as training:
                with self.assertRaisesRegex(ValueError, "未覆盖"):
                    launch("control", report)
                sample = Path(directory) / "input"
                sample.write_text("changed", encoding="utf-8")
                value["files"] = {"input": dict(path=str(sample), sha256="old")}
                report.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "身份改变"):
                    launch("control", report)
                training.assert_not_called()

    def test_continuation_configs_only_change_data_and_output(self):
        configs = {arm: load_training_run_config(path) for arm, path in CONFIGS.items()}
        validate_pair(configs)
        self.assertEqual(configs["repaired"].trainer.epochs, 4)
        self.assertEqual(configs["repaired"].model_config["stop_threshold"], .5)

    def test_recovery_maneuver_does_not_change_parent_scene_identity(self):
        parent = dict(task_id="original", scene_name="S2", difficulty=dict(maneuver="reverse"))
        recovered = dict(parent, difficulty=dict(maneuver="forward"),
            recovery=dict(source_task_id="original", source_dataset_index=0, rollout_step=10))
        self.assertIs(reconstruction_parent(recovered, [parent]), parent)
        self.assertEqual(recovered["difficulty"]["maneuver"], "forward")
        with self.assertRaises(ValueError):
            reconstruction_parent(recovered, [dict(parent, task_id="wrong")])

    def test_backtracks_and_late_scene_survive_with_equal_budget(self):
        metadata = fixture()
        selected, target = select_stratified_recoveries(metadata, seed=42)
        self.assertEqual(target, 3)
        self.assertEqual(len(selected), 7)
        self.assertTrue({0, len(metadata)-1, len(metadata)-2} <= set(selected))
        self.assertTrue(any(metadata[i]["scene_name"] == "A" and
                            metadata[i].get("recovery") and
                            metadata[i]["difficulty"]["maneuver"] == "forward" for i in selected))
        self.assertEqual((selected, target), select_stratified_recoveries(metadata, seed=42))

    def test_reverse_majority_is_handled_symmetrically(self):
        metadata = fixture()
        for item in metadata:
            item["difficulty"]["maneuver"] = {"forward": "reverse", "reverse": "forward"}[item["difficulty"]["maneuver"]]
        selected, target = select_stratified_recoveries(metadata)
        self.assertEqual(target, 3)
        self.assertTrue({len(metadata)-1, len(metadata)-2} <= set(selected))

    def test_infeasible_protection_and_duplicate_sources_are_rejected(self):
        with self.assertRaises(ValueError):
            select_stratified_recoveries([row("A", "reverse", 0),
                row("Z", "forward", 0, "collision_backtrack"),
                row("Z", "forward", 1, "collision_backtrack")])
        value = row("A", "forward", 0)
        with self.assertRaises(ValueError):
            select_stratified_recoveries([value, value, row("A", "reverse", 0)])

    def test_default_cli_function_preserves_history_only_when_explicit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);source = root / "source.npz"
            write_archive(source, fixture())
            default = balance(source, root / "new.npz", root / "new.json")
            legacy = balance(source, root / "legacy.npz", None, selection="legacy_prefix")
            self.assertEqual(default["samples_after"], legacy["samples_after"])
            self.assertEqual(default["selection"], "scene_stratified")
            self.assertTrue(any(key.startswith("Z|") for key in default["recovery_groups_after"]))
            self.assertFalse(any(key.startswith("Z|") for key in legacy["recovery_groups_after"]))
            with np.load(root / "new.npz", allow_pickle=False) as data, np.load(source, allow_pickle=False) as old:
                np.testing.assert_array_equal(data["bevs"][0], old["bevs"][0])
            with self.assertRaises(FileExistsError):
                balance(source, root / "new.npz", None)
            with self.assertRaises(ValueError):
                balance(source, source, None)
            with self.assertRaises(ValueError):
                balance(source, root / "same", root / "same")


if __name__ == "__main__":
    unittest.main()
