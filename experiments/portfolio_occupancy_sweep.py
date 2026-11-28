"""用方向相关的区间外包矩形替代各向同性角点位移扣减。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import portfolio_occupancy_filter as original
from experiments import portfolio_occupancy_study as study
from experiments import reflected_prediction_study as paired
from training.reporting import atomic_write_json


def interval_gaps(sequences, state, points, half_extent, dt, prefix):
    """4个区间分别外包连续矩形运动；直行时不膨胀侧向尺寸。"""
    controls = np.asarray(sequences).reshape(len(sequences), -1, 2)
    pose = np.tile(state.to_array()[:3], (len(controls), 1))
    result = np.full(len(controls), np.inf)
    if not len(points):
        return result
    hx, hy = half_extent
    for k in range(prefix):
        v, omega = controls[:, k].T
        displacement = np.column_stack((v * np.cos(pose[:, 2]), v * np.sin(pose[:, 2]), omega)) * dt
        half_angle = np.abs(displacement[:, 2]) / 8.
        # Max corner projections over [-half_angle,+half_angle].
        ax = np.minimum(half_angle, np.arctan2(hy, hx))
        ay = np.minimum(half_angle, np.arctan2(hx, hy))
        rotated_x = hx * np.cos(ax) + hy * np.sin(ax)
        rotated_y = hy * np.cos(ay) + hx * np.sin(ay)
        for fraction in (.125, .375, .625, .875):
            center = pose + fraction * displacement
            c, s = np.cos(center[:, 2]), np.sin(center[:, 2])
            along_motion = np.abs(displacement[:, 0] * c + displacement[:, 1] * s) / 8.
            side_motion = np.abs(-displacement[:, 0] * s + displacement[:, 1] * c) / 8.
            delta = points[None] - center[:, None, :2]
            along = np.abs(delta[..., 0] * c[:, None] + delta[..., 1] * s[:, None]) - (rotated_x + along_motion)[:, None]
            side = np.abs(-delta[..., 0] * s[:, None] + delta[..., 1] * c[:, None]) - (rotated_y + side_motion)[:, None]
            signed = np.hypot(np.maximum(along, 0.), np.maximum(side, 0.)) + np.minimum(np.maximum(along, side), 0.)
            result = np.minimum(result, signed.min(axis=1))
        pose += displacement
    return result


class SweptOccupancyMPC(original.OccupancyFilteredMPC):
    def _solve(self, initial, ref, state):
        with patch.object(original, 'swept_gaps', new=interval_gaps):
            return super()._solve(initial, ref, state)


def run(root, mode, prefix, seed):
    output = root / 'directional-sweep'
    output.mkdir(parents=True, exist_ok=True)
    # Inherit consumed time once; no stage resets the cumulative exploration budget.
    if not (output / 'execution.json').exists() and (root / 'execution.json').exists():
        atomic_write_json(output / 'execution.json', paired.read(root / 'execution.json'))
    old_inputs = study.inputs
    def inputs():
        protocol, baseline, hashes = old_inputs()
        hashes[str(Path(__file__).resolve())] = study.short.sha256(Path(__file__))
        return protocol, baseline, hashes
    with patch.object(study, 'inputs', new=inputs), patch.object(study, 'OccupancyFilteredMPC', SweptOccupancyMPC):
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
