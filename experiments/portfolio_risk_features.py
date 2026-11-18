"""感知占据与私有 MPC 展开的候选特征。实验推理层不接触场景真值。"""

from copy import deepcopy

import numpy as np
from sim import DifferentialDriveModel


def preview_candidate(mpc, state, trajectory, steps=10):
    """以当前热启动和随机流预演一次，保留原控制器状态。"""
    controller = deepcopy(mpc)
    dynamics = DifferentialDriveModel(max_v=mpc.max_v, max_omega=mpc.max_omega)
    states = [state.to_array()[:3]]
    for _ in range(steps):
        command = controller.compute(trajectory, state)
        state = dynamics.step(state, command, mpc.dt)
        states.append(state.to_array()[:3])
    return np.asarray(states)


def occupied_in_world(bev, state):
    row, col = np.nonzero(bev.data[bev.channels.index("occupancy")] > 0)
    front, _, _, right = bev.extent
    x = front - (row + .5) * bev.resolution
    y = -right + (col + .5) * bev.resolution
    keep = np.hypot(x, y) <= 7.
    c, s = np.cos(state.yaw), np.sin(state.yaw)
    return np.column_stack((state.x + c * x[keep] - s * y[keep],
                            state.y + s * x[keep] + c * y[keep]))


def risk_features(returns, poses, goal, reference, length, width):
    """保留栅格距离、车身占据变化与候选进展，交给学习评分。"""
    angles = poses[:, 2]
    delta = returns[None] - poses[:, None, :2]
    c, s = np.cos(angles[:, None]), np.sin(angles[:, None])
    forward = np.abs(delta[..., 0] * c + delta[..., 1] * s) - length / 2
    side = np.abs(-delta[..., 0] * s + delta[..., 1] * c) - width / 2
    signed = np.hypot(np.maximum(forward, 0.), np.maximum(side, 0.)) + np.minimum(
        np.maximum(forward, side), 0.)
    gaps = signed.min(axis=1, initial=3.)
    point = np.array([goal.x, goal.y])
    end_errors = np.linalg.norm(poses[[0, -1], :2] - point, axis=1)
    movement = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum()
    endpoint = np.linalg.norm(reference.points[-1, :2] - point)
    return np.array([gaps.min(), gaps[0], gaps[-1], gaps.min() - gaps[0], gaps.mean(),
                     (gaps < 0.).mean(), (gaps < .125).mean(), (gaps < .25).mean(),
                     end_errors[0] - end_errors[-1], movement,
                     abs(angles[-1] - angles[0]), min(endpoint, 20.), min(end_errors[0], 20.)],
                    dtype=np.float32)
