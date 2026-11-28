import unittest
from experiments.shared_planner_benefit import benefit_gate, clustered_delta_interval


class BenefitGateTests(unittest.TestCase):
    def sample(self, **changes):
        row = dict(success_rate=.94, collision_rate=.05, episode_planning_mean_ms=100.,
                   planning_p95_ms=200., over_one_second_rate=0.)
        row.update(changes)
        return row

    def test_efficiency_without_safety_is_rejected(self):
        self.assertFalse(benefit_gate(self.sample(), self.sample(collision_rate=.06))["passed"])

    def test_twenty_percent_reduction_is_required(self):
        self.assertFalse(benefit_gate(self.sample(), self.sample(episode_planning_mean_ms=81., planning_p95_ms=160.))["passed"])
        self.assertTrue(benefit_gate(self.sample(), self.sample(episode_planning_mean_ms=80., planning_p95_ms=160.))["passed"])

    def test_basic_targets_are_strict(self):
        self.assertFalse(benefit_gate(self.sample(), self.sample(success_rate=.7))["passed"])

    def test_bootstrap_pairs_whole_parent(self):
        rows = [dict(parent_id=str(p), success=float(p % 2), collision=0) for p in range(6) for _ in range(3)]
        result = clustered_delta_interval(rows, rows)
        self.assertEqual(result["success_delta_95"], [0., 0.])
        self.assertEqual(result["parents"], 6)


if __name__ == "__main__":
    unittest.main()
