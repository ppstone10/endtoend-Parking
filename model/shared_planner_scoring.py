"""独立评分版本：不改基础共享轨迹模型及已审核银行的源码身份。"""

from pathlib import Path

import torch

from model.shared_planner import SharedNeuralPlanner, load_shared_planner


SCORING_SCHEMA = "shared-neural-scoring-v1"


def native_prefix_mask(stop_logits, threshold=.5):
    """float32原生首停，包含触发点；无触发时保留全部点。"""
    triggered = stop_logits.float().sigmoid() >= threshold
    first = triggered.long().argmax(dim=-1)
    first = torch.where(triggered.any(dim=-1), first, torch.full_like(first, stop_logits.shape[-1] - 1))
    return (torch.arange(stop_logits.shape[-1], device=stop_logits.device) <= first[..., None]).to(stop_logits.dtype)


class ScoringSharedNeuralPlanner(SharedNeuralPlanner):
    def __init__(self, *, pooling, **config):
        if pooling not in {"legacy", "native_prefix"}:
            raise ValueError("未知评分汇聚方式")
        super().__init__(**config)
        self.pooling = pooling

    def score_candidates(self, context, points, stop_logits):
        if self.pooling == "legacy":
            return super().score_candidates(context, points, stop_logits)
        yaw = points[..., 2]
        # 与基础模型保留相同特征和参数形状，唯一变化是有效前缀权重。
        features = torch.cat((points[..., :2] / 10., yaw.sin().unsqueeze(-1),
            yaw.cos().unsqueeze(-1), stop_logits.sigmoid().unsqueeze(-1)), dim=-1)
        mask = native_prefix_mask(stop_logits, self.stop_threshold)
        encoded = self.candidate_encoder(features)
        pooled = (encoded * mask[..., None]).sum(dim=-2) / mask.sum(dim=-1, keepdim=True)
        batch, heads = points.shape[:2]
        shared = context[:, None].expand(-1, heads, -1)
        identity = self.head_embedding.weight[None].expand(batch, -1, -1)
        return self.scorer(torch.cat((shared, pooled, identity), dim=-1))


def scoring_model_from_coordinates(checkpoint, pooling):
    original = load_shared_planner(checkpoint)
    model = ScoringSharedNeuralPlanner(pooling=pooling, **original.model_config)
    model.load_state_dict(original.state_dict(), strict=True)
    return model.eval()


def save_scoring_planner(path, model, *, provenance):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(dict(schema=SCORING_SCHEMA, model_config=model.model_config,
            scoring_config=dict(pooling=model.pooling), model_state=model.state_dict(), provenance=provenance), stream)


def load_scoring_planner(path, *, device="cpu"):
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if payload.get("schema") != SCORING_SCHEMA:
        raise ValueError("需要独立评分版本检查点")
    model = ScoringSharedNeuralPlanner(**payload["scoring_config"], **payload["model_config"])
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(device).eval()
