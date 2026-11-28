"""双侧长平行占据证据成立时才启用方向相关的控制过滤。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import portfolio_occupancy_study as study
from experiments import portfolio_occupancy_sweep as sweep
from experiments import portfolio_cell_clear_recovery as recovery
from experiments.portfolio_mpc_handoff import NominalPreviewMPC
from experiments import reflected_prediction_study as paired
from training.reporting import atomic_write_json


def corridor_evidence(points, state, goal, length, width, resolution):
    """按目标轴检验两侧各至少1.5车长的平行占据支撑，不识别场景ID。"""
    if not len(points):
        return False
    delta = points - [state.x, state.y]
    c, s = np.cos(goal.yaw), np.sin(goal.yaw)
    along = delta[:, 0] * c + delta[:, 1] * s
    side = -delta[:, 0] * s + delta[:, 1] * c
    bin_width = max(.5, 2. * resolution)
    count = int(np.ceil(2. * length / bin_width))
    bins = np.floor((along + length) / bin_width).astype(int)
    offsets = []
    for sign in (-1, 1):
        keep = (bins >= 0) & (bins < count) & (sign * side > width / 2) & (sign * side < width)
        if not np.any(keep):
            return False
        candidates = np.unique(np.round(side[keep] / resolution)) * resolution
        supported = [(len(np.unique(bins[keep & (np.abs(side - value) <= resolution / np.sqrt(2.))])), value)
                     for value in candidates]
        support, offset = max(supported)
        if support < .75 * count:
            return False
        offsets.append(offset)
    return bool(width + 2 * resolution / np.sqrt(2.) < offsets[1] - offsets[0] <= 2 * width)


class CorridorSource(recovery.CellClearRecoverySource):
    def next_trajectory(self, state):
        self.mpc.corridor_state = state
        self.mpc.corridor_goal = self._goal
        return super().next_trajectory(state)


class CorridorMPC(sweep.SweptOccupancyMPC):
    corridor_active = False

    def observe(self, points, length, width, resolution):
        super().observe(points, length, width, resolution)
        self.corridor_active = corridor_evidence(points, self.corridor_state, self.corridor_goal,
                                                 length, width, resolution)

    def _solve(self, initial, ref, state):
        if self.nominal_preview or not self.corridor_active:
            return NominalPreviewMPC._solve(self, initial, ref, state)
        return super()._solve(initial, ref, state)


def run(root, mode, prefix, seed):
    output = root / 'corridor'
    output.mkdir(parents=True, exist_ok=True)
    parent = root / 'directional-sweep' / 'execution.json'
    if not (output / 'execution.json').exists() and parent.exists():
        atomic_write_json(output / 'execution.json', paired.read(parent))
    old_inputs = study.inputs
    def inputs():
        protocol, baseline, hashes = old_inputs()
        for path in (Path(__file__), Path(sweep.__file__)):
            hashes[str(path.resolve())] = study.short.sha256(path)
        return protocol, baseline, hashes
    with patch.object(study, 'inputs', new=inputs), patch.object(study, 'OccupancyFilteredMPC', CorridorMPC), \
            patch.object(recovery, 'CellClearRecoverySource', CorridorSource):
        study.run(output, mode, prefix, seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=('smoke', 'screen', 'target', 'full'), default='smoke')
    parser.add_argument('--prefix', type=int, choices=(1, 10), default=1)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.mode, args.prefix, args.seed)
