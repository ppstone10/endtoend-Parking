import unittest
from types import SimpleNamespace
import numpy as np

from experiments.candidate_future_rng import delayed_reseed,pair_label


class FutureRngTests(unittest.TestCase):
    def test_reseed_is_delayed_once_and_only_changes_future_generator(self):
        source=SimpleNamespace(mpc=SimpleNamespace(search_counts={'solves':0},_rng=np.random.default_rng(7)))
        old=np.random.default_rng(7)
        def original(instance,state):return float(instance.mpc._rng.random())
        wrapped=delayed_reseed(original,10,13)
        self.assertEqual(wrapped(source,None),float(old.random()))
        source.mpc.search_counts['solves']=9
        self.assertEqual(wrapped(source,None),float(old.random()))
        source.mpc.search_counts['solves']=10
        future=np.random.default_rng(13)
        self.assertEqual(wrapped(source,None),float(future.random()))
        self.assertEqual(source._future_rng_step,10)
        source.mpc.search_counts['solves']=20
        self.assertEqual(wrapped(source,None),float(future.random()))

    def test_pair_label_is_success_difference_not_collision_probability(self):
        self.assertEqual(pair_label(dict(success=False),dict(success=True)),'gain')
        self.assertEqual(pair_label(dict(success=False),dict(success=False)),'tie')
        self.assertEqual(pair_label(dict(success=True),dict(success=False)),'harm')


if __name__=='__main__':unittest.main()
