import unittest
from experiments.shared_selection_cache import expanded_query_steps


class SelectionCacheTests(unittest.TestCase):
    def test_last_query_is_added_without_removing_existing_three(self):
        row=dict(frames=[dict(step=i) for i in (0,10,20,30,40,50,60)])
        self.assertEqual(expanded_query_steps(row),[0,30,40,60])

    def test_short_episode_deduplicates_query_zero(self):
        self.assertEqual(expanded_query_steps(dict(frames=[dict(step=0)])),[0])


if __name__=='__main__':unittest.main()
