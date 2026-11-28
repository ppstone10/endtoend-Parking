from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np

from interfaces import Trajectory, VehicleState
from experiments.neural_dynamic_retention import HoldingCandidateSource


class RetentionTests(unittest.TestCase):
    def test_retention_preserves_reference_identity_and_does_not_predict(self):
        source = object.__new__(HoldingCandidateSource)
        reference = Trajectory(np.array([[0.,0.,0.],[1.,0.,0.]]),.2)
        source.held_reference = reference
        source.forced_head = 'position'
        source.mpc = SimpleNamespace(search_counts={'solves':20})
        source.budget = SimpleNamespace(check=lambda:None)
        source.counts, source.call_ms, source.decisions = Counter(), [], []
        chosen, elapsed = source.next_trajectory(VehicleState(.1,0,0))
        self.assertIs(chosen,reference)
        self.assertEqual(elapsed,0.)
        self.assertEqual(source.counts['held_position'],1)
        self.assertEqual(source.decisions[-1]['step'],20)


if __name__=='__main__': unittest.main()
