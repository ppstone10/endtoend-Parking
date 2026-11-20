import unittest
from types import SimpleNamespace
from unittest.mock import patch

from experiments import portfolio_continuation_screen as screen
from experiments import portfolio_mpc_handoff as handoff
from experiments.portfolio_arrival_value import arrival_labels
from experiments.portfolio_single_intervention import SingleInterventionSource


class TestPortfolioArrivalValue(unittest.TestCase):
    def test_labels_use_final_arrival_and_keep_original_records(self):
        task = {'frames': [{'candidates': [dict(success=False, hit30=False), dict(success=True, hit30=False)]}]}
        before = task['frames'][0]['candidates']
        converted = arrival_labels([task])[0]['frames'][0]['candidates']
        self.assertEqual([c['hit30'] for c in converted], [True, False])
        self.assertEqual([c['hit30'] for c in before], [False, False])

    def test_first_extra_switch_disables_only_extra_ranking(self):
        source = SingleInterventionSource.__new__(SingleInterventionSource)
        source.mpc = SimpleNamespace(search_counts={'solves': 20})
        base, alternative = object(), object()

        def switch(self, state):
            handoff.NominalPreviewSource.next_trajectory(self, state)
            return alternative, 0.

        with patch.object(handoff.NominalPreviewSource, 'next_trajectory', return_value=(base, 0.)), patch.object(
                screen.ContinuationSource, 'next_trajectory', autospec=True, side_effect=switch) as extra:
            self.assertIs(source.next_trajectory(None)[0], alternative)
            self.assertEqual(source.intervention_step, 20)
            self.assertIs(source.next_trajectory(None)[0], base)
            extra.assert_called_once()
