import math
import unittest

import numpy as np
import torch

from experiments import portfolio_preference as preference
from experiments.portfolio_preference_data import goal_features, sample_steps
from interfaces import GoalPose


def option(arm, success):
    return dict(arm=arm, success=success, failure=None if success else "collision",
                features=[0.] * 9 + [.5], goal_features=[], score=0.)


class TestPortfolioPreference(unittest.TestCase):
    def test_pair_labels_and_probabilities_reverse(self):
        reached, failed = option("reference", True), option("alternative", False)
        self.assertEqual(preference.pair_label(reached, failed), preference.HARM)
        self.assertEqual(preference.pair_label(failed, reached), preference.GAIN)
        self.assertEqual(preference.pair_label(reached, reached), preference.TIE)
        head = preference.PreferenceHead(4)
        left, right = torch.randn(3, 4), torch.randn(3, 4)
        torch.testing.assert_close(head(left, right), head(right, left).flip(-1))

    def test_goal_heading_is_circular_and_goal_frame_rotates_position(self):
        goal = GoalPose(2., 3., math.pi / 2)
        point = np.array([[2., 4., -math.pi / 2]])
        shifted = point + np.array([[0., 0., 2 * math.pi]])
        encoded = goal_features(point, goal).reshape(4, 4)
        np.testing.assert_allclose(encoded[0], [1., 0., -1., 0.], atol=1e-6)
        np.testing.assert_allclose(encoded.ravel(), goal_features(shifted, goal), atol=1e-6)

    def test_sample_steps_keeps_original_and_start(self):
        self.assertEqual(sample_steps([0, 10, 20, 30, 40], 30), [0, 20, 30])
        self.assertEqual(sample_steps([0, 10, 20, 30, 40], 0), [0, 20, 40])
        self.assertEqual(sample_steps([0], 0), [0])

    def test_wrong_first_intervention_consumes_later_recovery(self):
        task = dict(index=7, task_id="one", scene="S4", success=False, frames=[
            dict(step=0, selected="reference", candidates=[option("reference", False), option("early", False)]),
            dict(step=50, selected="reference", candidates=[option("reference", False), option("later", True)]),
        ])
        row, = preference.assess([task], lambda _: (1, 1))
        self.assertTrue(row["recoverable"] and row["top_arrival"])
        self.assertFalse(row["success"])
        self.assertEqual(row["first"]["step"], 0)

    def test_fixed_confidence_requires_gain_and_limits_harm(self):
        class FixedHead:
            def __init__(self, probabilities):
                self.logits = torch.log(torch.tensor(probabilities))

            def __call__(self, reference, alternatives):
                return self.logits

        base, other = option("reference", True), option("alternative", False)
        center, scale = torch.zeros(11), torch.ones(11)
        self.assertEqual(preference.preference_decision(
            (FixedHead([[.08, .27, .65]]), center, scale), [base, other]), (1, 1))
        self.assertEqual(preference.preference_decision(
            (FixedHead([[.19, .16, .65]]), center, scale), [base, other]), (1, 0))
        self.assertEqual(preference.preference_decision(
            (FixedHead([[.05, .60, .35]]), center, scale), [base, other]), (1, 0))
