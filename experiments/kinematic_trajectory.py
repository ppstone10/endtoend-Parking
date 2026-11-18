"""实验用整段动作读出。复用已训练的位姿序列和停止头做热启动。"""

import torch

from experiments.kinematic_prefix_probe import integrate_prefix
from model.prediction import TrajectoryPrediction


def project_points(points, dt, max_v, max_omega):
    """从网络增量读出差速动作并积分，保留原序列的时间网格。"""
    if points.shape[1] == 1:
        return points * 0
    xy_delta = points[:, 1:, :2] - points[:, :-1, :2]
    yaw_targets = torch.cat((torch.zeros_like(points[:, :1, 2]), points[:, 1:, 2]), dim=1)
    yaw_delta = torch.diff(yaw_targets, dim=1)
    wrapped = torch.atan2(yaw_delta.sin(), yaw_delta.cos())
    rotation = wrapped.clamp(-max_omega * dt, max_omega * dt)
    heading = rotation.cumsum(dim=1) - .75 * rotation
    # 两个半步欧拉位移的合方向。投影后仍可向车尾移动。
    signed_distance = xy_delta[..., 0] * heading.cos() + xy_delta[..., 1] * heading.sin()
    v = signed_distance / (dt * (rotation / 4).cos())
    limits = points.new_tensor([max_v, max_omega])
    normalized = torch.stack((v, rotation / dt), dim=-1) / limits
    # 首秒积分器接收 tanh 前的动作。变换保留有符号读出和限速。
    return integrate_prefix(normalized.clamp(-1 + 1e-6, 1 - 1e-6).atanh(), dt, limits)


def project_prediction(prediction, dt, limits):
    return TrajectoryPrediction(project_points(prediction.points, dt, *limits), prediction.stop_logits)
