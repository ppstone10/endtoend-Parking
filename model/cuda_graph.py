"""Optional fixed-shape CUDA Graph execution for trajectory prediction."""

from __future__ import annotations

import numpy as np
import torch

from interfaces import Trajectory
from interfaces.bev import assert_camera_projection_matches


class CudaGraphTrajectoryPredictor:
    """Capture one model replica for serial, batch-one inference."""

    @torch.no_grad()
    def __init__(self, model, bev_shape):
        self.model = model.eval()
        self.bev_shape = tuple(bev_shape)
        device = next(model.parameters()).device
        if device.type != "cuda":
            raise ValueError("CUDA Graph requires a model on CUDA")
        self.bev = torch.zeros((1, *self.bev_shape), device=device)
        self.goal = torch.zeros((1, 3), device=device)
        self.state = torch.zeros((1, 2), device=device)

        def forward():
            prediction = model.forward_with_stop(self.bev, self.goal, self.state)
            return prediction.points, prediction.stop_logits.sigmoid() >= model.stop_threshold

        with torch.cuda.device(device):
            current = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    forward()
            current.wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.points, self.stopped = forward()

    @torch.no_grad()
    def predict(self, bev, goal, state):
        if tuple(bev.shape) != self.bev_shape:
            raise ValueError(f"Expected BEV shape {self.bev_shape}, received {bev.shape}")
        assert_camera_projection_matches(bev.camera_projection, self.model.camera_projection,
                                         target_channel=self.model.target_channel)
        self.bev[0].copy_(torch.as_tensor(bev.data, dtype=torch.float32, device="cpu"))
        self.goal[0].copy_(torch.tensor([goal.x, goal.y, goal.yaw], dtype=torch.float32, device="cpu"))
        self.state[0].copy_(torch.tensor([state.v, state.omega], dtype=torch.float32, device="cpu"))
        self.graph.replay()
        stops = np.flatnonzero(self.stopped[0].cpu().numpy())
        length = int(stops[0]) + 1 if stops.size else self.model.max_horizon
        points = self.points[0, :length].cpu().numpy().astype(np.float32)
        return Trajectory(points=points, dt=self.model.dt)
