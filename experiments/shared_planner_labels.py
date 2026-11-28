"""仅离线teacher停止标注：选原神经序列已有的安全目标前缀。"""

from __future__ import annotations

import numpy as np

from interfaces import Trajectory, VehicleState
from runtime import NetworkSource


def goal_prefix_label(path, state, goal, margin_checker, terminal):
    """不生成坐标；首个安全目标窗口内取位姿误差最小的原神经点。"""
    points = NetworkSource._to_global(path.points, state)
    previous = state.to_array()[:3]
    if not margin_checker.pose_free(*previous):
        return None
    supported = []
    for index, point in enumerate(points):
        if not margin_checker.swept_segment_free(previous, point):
            break
        pose = VehicleState(*point)
        if terminal.reached(pose, goal):
            cost = (terminal.pos_err(pose, goal) / terminal.tol_pos) ** 2
            cost += (terminal.yaw_err(pose, goal) / terminal.tol_yaw) ** 2
            supported.append((cost, index))
        elif supported:
            break
        previous = point
    if not supported:
        return None
    _, end = min(supported)
    prefix = path.points[:end + 1].copy()
    if not np.array_equal(prefix, path.points[:end + 1]):
        raise ValueError("离线标注不能改变原神经点值")
    return Trajectory(prefix, path.dt)
