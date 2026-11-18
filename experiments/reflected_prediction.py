"""仿真实验用左右反射聚合，保持当前网络和停车阈值。"""

import numpy as np
import torch

from interfaces import Trajectory
from interfaces.bev import assert_camera_projection_matches


class ReflectedPredictor:
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def predict(self, bev, goal, state):
        model = self.model
        assert_camera_projection_matches(bev.camera_projection, model.camera_projection,
                                         target_channel=model.target_channel)
        if bev.extent[2] != bev.extent[3]:
            raise ValueError("横向反射要求左右感知范围一致")
        original = torch.as_tensor(bev.data, dtype=torch.float32)
        features = torch.stack((original, original.flip(-1)))
        goals = torch.tensor([[goal.x, goal.y, goal.yaw], [goal.x, -goal.y, -goal.yaw]],
                             dtype=torch.float32)
        dynamics = torch.tensor([[state.v, state.omega], [state.v, -state.omega]], dtype=torch.float32)
        prediction = model.forward_with_stop(features, goals, dynamics)
        raw, reflected = prediction.points
        mirror_back = reflected * raw.new_tensor([1., -1., -1.])
        middle = (raw + mirror_back) * .5
        difference = mirror_back[:, 2] - raw[:, 2]
        middle[:, 2] = raw[:, 2] + .5 * torch.atan2(difference.sin(), difference.cos())
        probabilities = prediction.stop_logits.sigmoid().mean(dim=0)
        stops = torch.where(probabilities >= model.stop_threshold)[0]
        length = int(stops[0]) + 1 if stops.numel() else model.max_horizon
        points = middle[:length].cpu().numpy().astype(np.float32, copy=False)
        return Trajectory(points, model.dt)
