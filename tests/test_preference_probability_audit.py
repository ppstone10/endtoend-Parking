import unittest
import torch

from experiments.preference_probability_audit import corrected_probabilities
from experiments.preference_correction_confirmation import eligible_cv,pilot_breakthrough


class PreferenceProbabilityTests(unittest.TestCase):
    def test_inverse_weight_recovers_known_ideal_posterior(self):
        posterior=torch.tensor([[.1,.8,.1],[.6,.3,.1]])
        weights=torch.tensor([2.,.5,5.])
        weighted=posterior*weights
        weighted/=weighted.sum(-1,keepdim=True)
        torch.testing.assert_close(corrected_probabilities(weighted.log(),weights),posterior)

    def test_equal_weights_preserve_scores_and_bad_weights_rejected(self):
        logits=torch.tensor([[1.,2.,3.]])
        torch.testing.assert_close(corrected_probabilities(logits,torch.ones(3)),logits.softmax(-1))
        with self.assertRaises(ValueError):corrected_probabilities(logits,torch.tensor([1.,0.,2.]))

    def test_single_parent_gain_is_not_development_qualification(self):
        metrics=dict(arrived=93,introduced_parent_ids=[],recovered_parent_ids=['one'],scenes={})
        self.assertFalse(eligible_cv(metrics,dict(arrived=92)))

    def test_independent_safety_tie_is_allowed_but_global_target_not_implied(self):
        confirmation=dict(status='passed',new_success=15,metrics=dict(gains=['a','b','c','d'],losses=[]))
        independent=dict(status='quality_rejected',rows=[dict(arm='new',success=True,collision=False) for _ in range(4)],
            metrics=dict(gains=[],losses=[],introduced_collisions=[],
                scenes={'S4':{'old':dict(success=4,collision=0),'new':dict(success=4,collision=0)}}))
        self.assertTrue(pilot_breakthrough(confirmation,independent))
        independent['rows'][0]['collision']=True
        self.assertFalse(pilot_breakthrough(confirmation,independent))
        independent['rows'][0]['collision']=False
        independent['metrics']['introduced_collisions']=['unsafe']
        self.assertFalse(pilot_breakthrough(confirmation,independent))
        self.assertFalse(pilot_breakthrough(confirmation,None))


if __name__=='__main__':unittest.main()
