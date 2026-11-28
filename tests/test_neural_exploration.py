from contextlib import nullcontext
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from experiments.neural_exploration import charged_seconds
from experiments.shared_selection_calibration import choose_frame, query_steps


class ExplorationTests(unittest.TestCase):
    def test_parallel_activity_is_charged_as_sum_not_wall_time(self):
        events = [dict(start=10., end=30.), dict(start=10., end=None)]
        self.assertEqual(charged_seconds(events, 40.), 50.)

    def test_query_steps_are_deduplicated_for_short_episodes(self):
        self.assertEqual(query_steps({'frames': [{'step': 0}]}), [0])
        self.assertEqual(query_steps({'frames': [{'step': i} for i in (0, 10, 20, 30, 40)]}), [0, 20])

    def test_low_primary_risk_does_not_force_alternative_or_previous(self):
        net = nn.Sequential(nn.Linear(13, 24), nn.Tanh(), nn.Linear(24, 1))
        for parameter in net.parameters(): parameter.data.zero_()
        net[2].bias.data.fill_(-2.)
        frame = dict(names=['position', 'reflection', 'continued', 'no_position', 'previous'], features=[[0.] * 13 for _ in range(5)])
        self.assertEqual(choose_frame((net, torch.zeros(13), torch.ones(13)), frame), 'position')


if __name__ == '__main__': unittest.main()
