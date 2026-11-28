import unittest
import torch
from torch import nn

from experiments.shared_selection_confidence import choose, qualified
from experiments.shared_selection_calibration import choose_frame


class ConfidenceTests(unittest.TestCase):
    def frame_and_head(self, logits):
        features = [[0.] * 13 for _ in logits]
        for f, logit in zip(features, logits, strict=True):
            f[0], f[9] = logit, .4
        net = nn.Linear(13, 1, bias=False)
        net.weight.data.zero_()
        net.weight.data[0, 0] = 1.
        return dict(names=['position','reflection','continued','no_position','previous'], features=features), (net,torch.zeros(13),torch.ones(13))

    def test_default_confidence_preserves_canonical_previous_selection(self):
        frame, head = self.frame_and_head([3.,2.,2.,2.,-3.])
        self.assertEqual(choose(head,frame,.65,.35),choose_frame(head,frame))
        self.assertEqual(choose(head,frame,.65,.35),'previous')

    def test_lower_gate_can_select_without_changing_features(self):
        frame, head = self.frame_and_head([-2.,-4.,-2.,-2.,-2.])
        self.assertEqual(choose(head,frame,.65,.35),'position')
        self.assertEqual(choose(head,frame,.01,.005),'reflection')
        self.assertEqual(frame['features'][1][0],-4.)

    def test_loss_or_recovery_cannot_override_new_collision_gate(self):
        baseline=dict(arrived=9,collision=3)
        self.assertFalse(qualified(dict(arrived=10,collision=2,recovered=2,introduced=1),baseline))
        self.assertFalse(qualified(dict(arrived=9,collision=3,recovered=0,introduced=0),baseline))
        self.assertTrue(qualified(dict(arrived=10,collision=2,recovered=1,introduced=0),baseline))


if __name__=='__main__': unittest.main()
