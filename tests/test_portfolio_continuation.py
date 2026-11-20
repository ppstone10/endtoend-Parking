import unittest

import numpy as np

from experiments.portfolio_continuation_ranker import choose, choose_with_benefit, feature_matrix, samples


def candidate(movement, score, *, hit10=False, hit30=False):
    return dict(features=[0.] * 9 + [movement] + [0.] * 3, score=score, hit10=hit10, hit30=hit30)


class TestContinuationRanker(unittest.TestCase):
    def test_keep_current_below_threshold_and_require_motion(self):
        options = [candidate(0., .2), candidate(.6, .8), candidate(.4, .5)]
        self.assertEqual(choose(1, options, np.array([.1, .55, .1])), 1)
        self.assertEqual(choose(1, options, np.array([.1, .9, .2])), 2)
        self.assertEqual(choose(1, options, np.array([.1, .9, .7])), 1)

    def test_three_round_label_and_runtime_features_match(self):
        entry = candidate(.2, .4, hit10=False, hit30=True)
        converted = samples([dict(frames=[dict(candidates=[entry])])])[0]['rows'][0]['candidates'][0]
        self.assertIsNotNone(converted['hit_step'])
        np.testing.assert_array_equal(converted['features'], feature_matrix([entry])[0])

    def test_recoverability_gate_can_select_before_absolute_risk_rises(self):
        options = [candidate(.6, .2), candidate(.4, .1)]
        self.assertEqual(choose_with_benefit(0, options, np.array([.3, .1]), .7), 1)
        self.assertEqual(choose_with_benefit(0, options, np.array([.3, .1]), .3), 0)
        self.assertEqual(choose_with_benefit(0, options, np.array([.3, .4]), .7), 0)
