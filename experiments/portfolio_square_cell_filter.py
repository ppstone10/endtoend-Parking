"""直接用BEV格子的定向正方形做SAT，不使用格外接圆。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import portfolio_occupancy_filter as original
from experiments import portfolio_occupancy_study as study
from experiments import portfolio_occupancy_sweep as sweep
from experiments import portfolio_corridor_filter as corridor
from experiments import portfolio_cell_clear_recovery as recovery
from experiments.portfolio_mpc_handoff import NominalPreviewMPC
from experiments import reflected_prediction_study as paired
from training.reporting import atomic_write_json


def square_separations(poses, points, half_extent, cell_half, cell_yaw):
    """矩形与定向格子的四分离轴余量；>=0表示没有面积相交。"""
    poses = np.asarray(poses)
    if not len(points):
        return np.full(poses.shape[:-1], np.inf)
    delta = points - poses[..., None, :2]
    c, s = np.cos(poses[..., 2]), np.sin(poses[..., 2])
    relative = poses[..., 2] - cell_yaw
    cr, sr = np.abs(np.cos(relative)), np.abs(np.sin(relative))
    extents = np.broadcast_to(half_extent, (*poses.shape[:-1], 2))
    hx, hy = extents[..., 0], extents[..., 1]
    a = cell_half * (cr + sr)
    along = np.abs(delta[..., 0] * c[..., None] + delta[..., 1] * s[..., None]) - (hx + a)[..., None]
    side = np.abs(-delta[..., 0] * s[..., None] + delta[..., 1] * c[..., None]) - (hy + a)[..., None]
    cg, sg = np.cos(cell_yaw), np.sin(cell_yaw)
    grid_x = np.abs(delta[..., 0] * cg + delta[..., 1] * sg) - (cell_half + hx * cr + hy * sr)[..., None]
    grid_y = np.abs(-delta[..., 0] * sg + delta[..., 1] * cg) - (cell_half + hx * sr + hy * cr)[..., None]
    return np.maximum.reduce((along, side, grid_x, grid_y)).min(axis=-1)


def square_swept_gaps(sequences, state, points, half_extent, dt, prefix, cell_half, cell_yaw):
    controls = np.asarray(sequences).reshape(len(sequences), -1, 2)
    pose = np.tile(state.to_array()[:3], (len(controls), 1))
    result = np.full(len(controls), np.inf)
    hx, hy = half_extent
    for k in range(prefix):
        v, omega = controls[:, k].T
        displacement = np.column_stack((v * np.cos(pose[:, 2]), v * np.sin(pose[:, 2]), omega)) * dt
        half_angle = np.abs(displacement[:, 2]) / 8.
        ax = np.minimum(half_angle, np.arctan2(hy, hx)); ay = np.minimum(half_angle, np.arctan2(hx, hy))
        rx = hx * np.cos(ax) + hy * np.sin(ax); ry = hy * np.cos(ay) + hx * np.sin(ay)
        for fraction in (.125, .375, .625, .875):
            center = pose + fraction * displacement
            c, s = np.cos(center[:, 2]), np.sin(center[:, 2])
            move_x = np.abs(displacement[:, 0] * c + displacement[:, 1] * s) / 8.
            move_y = np.abs(-displacement[:, 0] * s + displacement[:, 1] * c) / 8.
            extent = np.column_stack((rx + move_x, ry + move_y))
            result = np.minimum(result, square_separations(center, points, extent, cell_half, cell_yaw))
        pose += displacement
    return result


class SquareCellMPC(corridor.CorridorMPC):
    def observe(self, points, length, width, resolution):
        super().observe(points, length, width, resolution)
        self.grid_half = resolution / 2.
        self.grid_yaw = self.corridor_state.yaw

    def _solve(self, initial, ref, state):
        if self.nominal_preview or not self.corridor_active:
            return NominalPreviewMPC._solve(self, initial, ref, state)
        # Offset both scores by the unchanged legacy radius: the comparison in the
        # parent filter becomes SAT >= min(initial_SAT, 0), without changing retry.
        def pose_gap(poses, points, extent):
            return square_separations(poses, points, extent, self.grid_half, self.grid_yaw) + self.cell_radius
        def sweep_gap(sequences, current, points, extent, dt, prefix):
            return square_swept_gaps(sequences, current, points, extent, dt, prefix,
                                     self.grid_half, self.grid_yaw) + self.cell_radius
        before = len(self.filter_events)
        with patch.object(original, 'pose_gaps', new=pose_gap), patch.object(original, 'swept_gaps', new=sweep_gap):
            result = original.OccupancyFilteredMPC._solve(self, initial, ref, state)
        if len(self.filter_events) > before:
            self.filter_events[-1].update(gap_kind='square_sat_plus_radius', radius=self.cell_radius)
        return result


def run(root, mode, prefix, seed):
    output = root / 'square-cell'
    output.mkdir(parents=True, exist_ok=True)
    parent = root / 'corridor' / 'execution.json'
    if not (output / 'execution.json').exists() and parent.exists():
        atomic_write_json(output / 'execution.json', paired.read(parent))
    old_inputs = study.inputs
    def inputs():
        protocol, baseline, hashes = old_inputs()
        for path in (Path(__file__), Path(sweep.__file__), Path(corridor.__file__)):
            hashes[str(path.resolve())] = study.short.sha256(path)
        return protocol, baseline, hashes
    with patch.object(study, 'inputs', new=inputs), patch.object(study, 'OccupancyFilteredMPC', SquareCellMPC), \
            patch.object(recovery, 'CellClearRecoverySource', corridor.CorridorSource):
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
