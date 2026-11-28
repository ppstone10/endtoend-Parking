"""保持同一原生NN轨迹与正常重规划的诊断对照；不是新的路径生成算法。"""
import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import neural_dynamic_candidates as candidates
from experiments import shared_planner_benefit as base


class HoldingCandidateSource(candidates.CandidateSource):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.held_reference = None

    def next_trajectory(self, state):
        if self.held_reference is None:
            reference, elapsed = super().next_trajectory(state)
            if self.intervention is not None: self.held_reference = reference
            return reference, elapsed
        self.budget.check()
        # 必须原样返回同一个对象，以保留MPC游标和热启动，不重新拼接轨迹。
        reference = self.held_reference
        name = 'held_' + self.forced_head
        self.counts[name] += 1
        self.call_ms.append(0.)
        self.decisions.append(dict(step=self.mpc.search_counts['solves'], selected=name,
            global_sha256=base.trajectory_digest(reference.points)))
        return reference, 0.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--activity-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with patch.object(candidates, 'CandidateSource', HoldingCandidateSource):
        candidates.run(args.source, args.output, activity_source=args.activity_source,
                       hold_reference=True, extra_sources=(Path(__file__),))
