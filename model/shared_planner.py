"""独立研究模型：一次v2编码、多条神经轨迹和内部结果评分。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .prediction import TrajectoryPrediction
from .shared_decoder import decode_independent_heads
from .variants import MineParkingNetV2, _ConditionedGRUDecoder


CHECKPOINT_SCHEMA = "shared-neural-planner-v1"


@dataclass(frozen=True)
class CandidatePrediction:
    points: torch.Tensor          # B,K,N,3: local x,y,yaw
    stop_logits: torch.Tensor     # B,K,N
    outcome_logits: torch.Tensor  # B,K,2: arrival, collision

    @property
    def utility(self) -> torch.Tensor:
        outcomes = self.outcome_logits.sigmoid()
        return outcomes[..., 0] - 2. * outcomes[..., 1]

    @property
    def selected(self) -> torch.Tensor:
        return self.utility.argmax(dim=1)

    def select(self) -> TrajectoryPrediction:
        batch = torch.arange(len(self.points), device=self.points.device)
        return TrajectoryPrediction(self.points[batch, self.selected],
                                    self.stop_logits[batch, self.selected])


class SharedNeuralPlanner(MineParkingNetV2):
    """编码器和注意力共享，解码器独立；评分不调用MPC或外部教师。"""

    def __init__(self, *, head_names, bev_channels=5, max_horizon=320, dt=.2,
                 hidden_dim=128, base_channels=32, attention_heads=4,
                 stop_threshold=.5, target_channel="image", height_mode="semantic",
                 camera_projection="per_view_v2", spatial_encoding="sine_2d"):
        names = list(head_names)
        if (not names or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)):
            raise ValueError("head_names必须非空且名称唯一")
        if (target_channel, camera_projection, height_mode, spatial_encoding) != (
                "image", "per_view_v2", "semantic", "sine_2d"):
            raise ValueError("共享学生要求image/per_view_v2/semantic/sine_2d传感器契约")
        if not isinstance(max_horizon, int) or max_horizon < 1 or dt <= 0:
            raise ValueError("max_horizon与dt必须为正")
        config = dict(bev_channels=bev_channels, max_horizon=max_horizon, dt=dt,
                      hidden_dim=hidden_dim, base_channels=base_channels,
                      attention_heads=attention_heads, stop_threshold=stop_threshold,
                      target_channel=target_channel, height_mode=height_mode,
                      camera_projection=camera_projection, spatial_encoding=spatial_encoding)
        super().__init__(**config)
        del self.decoder
        self.head_names = tuple(names)
        self.model_config = dict(head_names=names, **config)
        self.trajectory_heads = nn.ModuleList([
            _ConditionedGRUDecoder(hidden_dim, hidden_dim, max_horizon) for _ in names])
        self.candidate_encoder = nn.Sequential(nn.Linear(5, hidden_dim), nn.ReLU())
        self.head_embedding = nn.Embedding(len(names), hidden_dim)
        self.scorer = nn.Sequential(nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, 2))

    def score_candidates(self, context, points, stop_logits):
        """编码候选本身，避免仅凭场景给头指定静态优先级。"""
        yaw = points[..., 2]
        features = torch.cat((points[..., :2] / 10., yaw.sin().unsqueeze(-1),
                              yaw.cos().unsqueeze(-1), stop_logits.sigmoid().unsqueeze(-1)), dim=-1)
        # 第一个点必存在，后续按尚未终止的概率汇聚；不把停止当场景真值。
        continuation = 1. - stop_logits.sigmoid()
        survival = torch.cat((torch.ones_like(continuation[..., :1]),
                              continuation[..., :-1].cumprod(dim=-1)), dim=-1)
        encoded = self.candidate_encoder(features)
        pooled = (encoded * survival.unsqueeze(-1)).sum(dim=-2) / (
            survival.sum(dim=-1, keepdim=True).clamp_min(1e-6))
        batch, heads = points.shape[:2]
        shared = context[:, None].expand(-1, heads, -1)
        identity = self.head_embedding.weight[None].expand(batch, -1, -1)
        return self.scorer(torch.cat((shared, pooled, identity), dim=-1))

    def forward_candidates(self, bev, goal, state, *, teacher_points=None,
                           teacher_forcing_ratio=0., sampling_generator=None, decode_mode="batched"):
        if teacher_points is not None and teacher_points.shape != (
                len(bev), len(self.head_names), self.max_horizon, 3):
            raise ValueError("teacher_points必须为(B,K,N,3)并匹配所有轨迹头")
        context = self._context(bev, goal, state)
        if decode_mode == "batched":
            points, stops = decode_independent_heads(self.trajectory_heads, context,
                teacher_points=teacher_points, teacher_forcing_ratio=teacher_forcing_ratio,
                sampling_generator=sampling_generator)
        elif decode_mode == "serial":
            predictions = [head(context,
                teacher_points=None if teacher_points is None else teacher_points[:, i],
                teacher_forcing_ratio=teacher_forcing_ratio, sampling_generator=sampling_generator)
                for i, head in enumerate(self.trajectory_heads)]
            points = torch.stack([prediction.points for prediction in predictions], dim=1)
            stops = torch.stack([prediction.stop_logits for prediction in predictions], dim=1)
        else:
            raise ValueError("decode_mode必须为batched或serial")
        return CandidatePrediction(points, stops, self.score_candidates(context, points, stops))

    def forward_with_stop(self, bev, goal, state, **kwargs):
        return self.forward_candidates(bev, goal, state, **kwargs).select()

    @torch.no_grad()
    def predict(self, bev, goal, state):
        if bev.camera_projection != "per_view_v2":
            raise ValueError("共享学生只接受实际per_view_v2图像BEV")
        return super().predict(bev, goal, state)

    def initialize_from_teachers(self, primary, teachers):
        """仅复制张量，不保存教师对象；异构表示合并后的能力必须重新训练验证。"""
        if len(teachers) != len(self.head_names):
            raise ValueError("教师数量与轨迹头不一致")
        for teacher in (primary, *teachers):
            for name in ("max_horizon", "dt", "target_channel", "height_mode", "camera_projection"):
                if getattr(teacher, name, None) != getattr(self, name):
                    raise ValueError(f"教师{name}与学生契约不一致")
            if not isinstance(teacher, MineParkingNetV2):
                raise ValueError("初始化仅支持v2轨迹网络")
        shared = {name: value for name, value in primary.state_dict().items()
                  if not name.startswith("decoder.")}
        current = self.state_dict()
        if any(name not in current or current[name].shape != value.shape
               for name, value in shared.items()):
            raise ValueError("主教师共享层维度不兼容")
        # Prevalidate all decoders before mutating the student.
        for head, teacher in zip(self.trajectory_heads, teachers, strict=True):
            if any(name not in head.state_dict() or head.state_dict()[name].shape != value.shape
                   for name, value in teacher.decoder.state_dict().items()):
                raise ValueError("教师解码器维度不兼容")
        self.load_state_dict(current | shared)
        for head, teacher in zip(self.trajectory_heads, teachers, strict=True):
            head.load_state_dict(teacher.decoder.state_dict())


def save_shared_planner(path, model, *, provenance):
    """新schema独立保存，拒绝覆盖；正式训练由独立计划管理检查点。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(dict(schema=CHECKPOINT_SCHEMA, model_config=model.model_config,
                        model_state=model.state_dict(), provenance=provenance), stream)


def load_shared_planner(path, *, device="cpu"):
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("共享模型checkpoint schema不兼容")
    model = SharedNeuralPlanner(**payload["model_config"])
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval()
