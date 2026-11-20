import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experiments import portfolio_failure_attribution as attribution
from experiments.portfolio_failure_attribution import describe_branches, select_controls


def candidate(arm, success, score=.1, movement=.5):
    return dict(arm=arm, success=success, score=score, steps=20,
                features=[0.] * 9 + [movement])


class TestFailureAttribution(unittest.TestCase):
    def test_full_success_is_required_not_short_term_safety(self):
        task = dict(frames=[dict(step=20, selected="position", candidates=[
            candidate("position", False), candidate("reflection", False)])])
        result = describe_branches(task)
        self.assertFalse(result["recoverable_in_sample"])
        self.assertIsNone(result["earliest_verified_sample_step"])

    def test_earliest_sample_and_gate_barriers_are_separate(self):
        task = dict(frames=[dict(step=30, selected="position", candidates=[
            candidate("position", False), candidate("reflection", True)]),
            dict(step=10, selected="position", candidates=[
                candidate("position", False, .9), candidate("continued", True, .2)])])
        result = describe_branches(task)
        self.assertEqual(result["earliest_verified_sample_step"], 10)
        self.assertEqual(result["successful_witnesses"][0]["gate_barriers"], [])
        self.assertIn("below_parent_trigger", result["successful_witnesses"][1]["gate_barriers"])

    def test_no_motion_success_witness_retains_switch_eligibility_limit(self):
        task = dict(frames=[dict(step=0, selected="position", candidates=[
            candidate("position", False, .9), candidate("other", True, .1, 0.)])])
        result = describe_branches(task)
        self.assertIn("insufficient_movement", result["successful_witnesses"][0]["gate_barriers"])

    def test_inconsistent_original_failure_branch_is_rejected(self):
        with self.assertRaises(ValueError):
            describe_branches(dict(frames=[dict(step=0, selected="position", candidates=[
                candidate("position", True)])]))

    def test_controls_include_all_s8_success_and_historical_regressions(self):
        def row(scene, success, task_type="T1"):
            return dict(success=success, meta=dict(scene_name=scene, task_type=task_type,
                        maneuver="forward", noise_level="clean"))
        baseline = {1: row("S4_dump_area", False), 2: row("S4_dump_area", True),
                    3: row("S8_weigh_station", True), 4: row("S8_weigh_station", True),
                    5: row("S6_loading_face", True),
                    **{i: row("S4_dump_area", True) for i in (171, 183, 188, 205)}}
        controls = select_controls(baseline, [1], [5])
        self.assertTrue({2, 3, 4, 5}.issubset(controls))
        self.assertNotIn(1, controls)

    def test_frozen_input_drift_is_rejected(self):
        with TemporaryDirectory(dir="runs/verification") as temporary:
            path = Path(temporary) / "input.txt"
            path.write_text("original", encoding="utf-8")
            digest = attribution.short.sha256(path)
            path.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "冻结输入漂移"):
                attribution.verify_hashes({str(path): digest})

    def test_completed_unit_cannot_disagree_with_report(self):
        with TemporaryDirectory(dir="runs/verification") as temporary:
            root = Path(temporary)
            unit = root / "units/task-1"
            unit.mkdir(parents=True)
            (unit / "completed.json").write_text("{}", encoding="utf-8")
            plan = dict(hashes={}, indices=[1])
            report = dict(status="completed", tasks=[dict(index=1, success=True)])
            with patch.object(attribution.paired, "read", side_effect=[plan, report]), patch.object(
                    attribution, "verify_unit", return_value=(dict(index=1, success=False), unit)):
                with self.assertRaisesRegex(ValueError, "完成单元与报告不符"):
                    attribution.verified_archive(root, "report.json", "tasks", "index")

    def test_report_missing_planned_task_is_rejected(self):
        with TemporaryDirectory(dir="runs/verification") as temporary:
            plan = dict(hashes={}, indices=[1, 2])
            report = dict(status="completed", tasks=[dict(index=1)])
            with patch.object(attribution.paired, "read", side_effect=[plan, report]):
                with self.assertRaisesRegex(ValueError, "归档分母错误"):
                    attribution.verified_archive(Path(temporary), "report.json", "tasks", "index")
