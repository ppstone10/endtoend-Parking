import tempfile
import unittest
from pathlib import Path

from experiments.portfolio_selection_full import EvaluationBudget, StopRequested, by_index, outcome_report


class TestPortfolioSelectionFull(unittest.TestCase):
    def test_stop_marker_survives_and_prevents_next_unit(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            budget = EvaluationBudget(30, 0., root)
            budget.check()
            (root / "STOP").touch()
            with self.assertRaises(StopRequested):
                budget.check()
            (root / "STOP").unlink()
            budget.check()

    def test_collision_to_oscillation_is_not_reported_as_arrival(self):
        meta = [{"dataset_index": i, "scene_name": "S8_test"} for i in range(2)]
        old = [
            dict(meta=meta[0], success=False, collision=True, failure="collision"),
            dict(meta=meta[1], success=True, collision=False, failure=None)]
        new = [
            dict(meta=meta[0], success=False, collision=False, failure="oscillation",
                 selection_ms=[1010.], portfolio_counts={"reflection": 1}),
            dict(meta=meta[1], success=True, collision=False, failure=None,
                 selection_ms=[40.], portfolio_counts={"position": 1})]
        result = outcome_report(by_index(old), new, [0, 1])
        self.assertEqual(result["comparison"]["gained"], [])
        self.assertEqual(result["transitions"]["collision->oscillation"], 1)
        self.assertEqual(result["outcomes"]["success"], 1)
        self.assertFalse(result["joint_target_met"])
        self.assertEqual(result["latency"]["over_1000ms"], 1)


if __name__ == "__main__":
    unittest.main()
