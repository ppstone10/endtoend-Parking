"""共享神经规划的离线银行契约、父任务隔离和分阶段损失。"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from model.network import endpoint_alignment_loss, terminal_pose_loss, variable_loss_fn


BANK_SCHEMA = "shared-planner-bank-v2"
SCORE_PREFIXES = ("candidate_encoder.", "head_embedding.", "scorer.")


def trajectory_fingerprint(model):
    """评分更新不改变轨迹身份；任何共享/轨迹张量变化都使旧评分银行失效。"""
    digest = hashlib.sha256(json.dumps(model.model_config, sort_keys=True).encode())
    for name, value in sorted(model.state_dict().items()):
        if name.startswith(SCORE_PREFIXES):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def parent_partition(parent_id):
    """约20%父任务内部留出；不能按帧或随机batch拆分。"""
    return "holdout" if int(hashlib.sha256(("shared-v1|" + parent_id).encode()).hexdigest()[:8], 16) % 5 == 0 else "fit"


def validate_sample(sample, *, head_names, max_horizon, forbidden_ids=(), kind=None, hidden_dim=None):
    required = {"sample_id", "parent_id", "partition", "bev", "goal", "state", "points", "mask",
                "outcomes", "eligible", "margin_steps", "reference_safe", "terminal_supported",
                "source_points", "source_mask", "target_policy"}
    if required - sample.keys():
        raise ValueError(f"银行样本缺字段：{sorted(required - sample.keys())}")
    if sample["parent_id"] in set(forbidden_ids):
        raise ValueError("评测父任务不能回灌训练银行")
    if not sample["parent_id"] or sample["partition"] != parent_partition(sample["parent_id"]):
        raise ValueError("父任务分组漂移")
    arrays = {name: np.asarray(sample[name]) for name in (
        "bev", "goal", "state", "points", "mask", "outcomes", "eligible", "margin_steps",
        "reference_safe", "terminal_supported", "source_points", "source_mask")}
    heads = len(head_names)
    shapes = dict(goal=(3,), state=(2,), points=(heads, max_horizon, 3), mask=(heads, max_horizon),
                  outcomes=(heads, 2), eligible=(heads,), margin_steps=(heads,),
                  reference_safe=(heads,), terminal_supported=(heads,),
                  source_points=(heads, max_horizon, 3), source_mask=(heads, max_horizon))
    if arrays["bev"].ndim != 3 or arrays["bev"].shape[0] != 5:
        raise ValueError("银行BEV必须是5通道传感器图像")
    for name, shape in shapes.items():
        if arrays[name].shape != shape:
            raise ValueError(f"银行{name}形状不匹配：{arrays[name].shape} != {shape}")
    if any(not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("银行样本存在非有限数值")
    mask = arrays["mask"]
    if not np.isin(mask, [0, 1]).all() or not (mask.sum(1) > 0).all():
        raise ValueError("候选mask必须为非空二值前缀")
    lengths = mask.sum(1).astype(int)
    if not np.array_equal(mask, np.arange(max_horizon)[None] < lengths[:, None]):
        raise ValueError("候选mask存在中间空洞")
    source_mask = arrays["source_mask"]
    source_lengths = source_mask.sum(1).astype(int)
    if not (source_lengths > 0).all() or not np.array_equal(
            source_mask, np.arange(max_horizon)[None] < source_lengths[:, None]):
        raise ValueError("原生候选mask必须是非空二值前缀")
    policy = sample["target_policy"]
    if policy not in {"native", "goal_prefix"} or (kind == "student" and policy != "native"):
        raise ValueError("学生候选禁止离线裁剪，教师仅允许显式前缀停止标注")
    if (lengths > source_lengths).any() or (policy == "native" and not np.array_equal(lengths, source_lengths)):
        raise ValueError("目标必须是原神经序列已有前缀")
    if not np.array_equal(arrays["points"][mask.astype(bool)], arrays["source_points"][mask.astype(bool)]):
        raise ValueError("离线停止标注改变了原神经点值")
    outcomes = arrays["outcomes"]
    if not np.isin(outcomes, [0, 1]).all() or (outcomes.sum(1) > 1).any():
        raise ValueError("到达/碰撞标签必须互斥二值")
    for name in ("eligible", "reference_safe", "terminal_supported"):
        if not np.isin(arrays[name], [0, 1]).all():
            raise ValueError(f"{name}必须为布尔值")
    if (arrays["margin_steps"] < 0).any() or not np.equal(arrays["margin_steps"], arrays["margin_steps"].astype(int)).all():
        raise ValueError("余量违规步数必须为非负整数")
    expected = (outcomes[:, 0] == 1) & (outcomes[:, 1] == 0) & (arrays["margin_steps"] == 0)
    expected &= arrays["reference_safe"].astype(bool) & arrays["terminal_supported"].astype(bool)
    if not np.array_equal(arrays["eligible"].astype(bool), expected):
        raise ValueError("不合格候选被标记为安全正轨迹")
    if kind == "student":
        for name, shape in (("student_context", (hidden_dim,)),
                            ("student_points", (heads, max_horizon, 3)),
                            ("student_stop_logits", (heads, max_horizon))):
            if name not in sample or np.asarray(sample[name]).shape != shape or not np.isfinite(sample[name]).all():
                raise ValueError(f"学生评分银行缺失或损坏缓存：{name}")
        raw_points = np.asarray(sample["student_points"])
        if not np.array_equal(raw_points[mask.astype(bool)], arrays["points"][mask.astype(bool)]):
            raise ValueError("评分缓存候选不等于实际执行的学生候选")
        for i, logits in enumerate(sample["student_stop_logits"]):
            # 原生float32 sigmoid可能把微小负logit舍入到0.5；不能用logit>=0替代。
            probabilities = torch.as_tensor(np.asarray(logits), dtype=torch.float32).sigmoid().numpy()
            stops = np.flatnonzero(probabilities >= .5)
            emitted_length = int(stops[0]) + 1 if len(stops) else max_horizon
            if emitted_length != lengths[i]:
                raise ValueError("评分缓存停止点与实际执行候选不一致")
    return arrays


def coverage(samples, head_names):
    result = {}
    for partition in ("fit", "holdout"):
        rows = [sample for sample in samples if sample["partition"] == partition]
        parents = {sample["parent_id"] for sample in rows}
        per_head = {name: len({sample["parent_id"] for sample in rows if sample["eligible"][i]})
                    for i, name in enumerate(head_names)}
        by_scene = {}
        for scene in sorted({sample.get("scene_name", "unspecified") for sample in rows}):
            scene_rows = [sample for sample in rows if sample.get("scene_name", "unspecified") == scene]
            by_scene[scene] = dict(parents=len({sample["parent_id"] for sample in scene_rows}),
                eligible_any_parents=len({sample["parent_id"] for sample in scene_rows if sample["eligible"].any()}),
                eligible_parents={name: len({sample["parent_id"] for sample in scene_rows if sample["eligible"][i]})
                                  for i, name in enumerate(head_names)})
        result[partition] = dict(samples=len(rows), parents=len(parents), eligible_parents=per_head, by_scene=by_scene)
    return result


def require_training_coverage(samples, head_names, *, phase, min_fit=8, min_holdout=2):
    info = coverage(samples, head_names)
    for partition, minimum in (("fit", min_fit), ("holdout", min_holdout)):
        if info[partition]["parents"] < minimum:
            raise ValueError(f"{partition}独立父任务不足{minimum}，拒绝正式训练")
        for i, name in enumerate(head_names):
            if phase == "coordinates" and info[partition]["eligible_parents"][name] < minimum:
                raise ValueError(f"{partition}/{name}安全到达正监督父任务不足{minimum}")
            if phase == "score":
                rows = [sample for sample in samples if sample["partition"] == partition]
                for outcome_index, outcome_name in ((0, "arrival"), (1, "collision")):
                    for label in (0, 1):
                        count = len({sample["parent_id"] for sample in rows
                                     if int(sample["outcomes"][i, outcome_index]) == label})
                        if count < min(2, minimum):
                            raise ValueError(f"{partition}/{name}/{outcome_name}={label}父任务不足，不能校准评分")
        for scene, scene_info in info[partition]["by_scene"].items():
            if scene.startswith(("S4_", "S8_")) and scene_info["eligible_any_parents"] < min(2, minimum):
                raise ValueError(f"{partition}/{scene}困难场景缺少安全正监督，不能以容易场景覆盖替代")
    return info


def batch_samples(samples, indices):
    names = ["bev", "goal", "state", "points", "mask", "outcomes", "eligible"]
    if all("student_context" in samples[i] for i in indices):
        names.extend(("student_context", "student_points", "student_stop_logits"))
    result = {name: torch.as_tensor(np.stack([samples[i][name] for i in indices]), dtype=torch.float32)
              for name in names}
    result["tolerance"] = torch.tensor([[samples[i].get("tol_pos", .3), samples[i].get("tol_yaw", np.deg2rad(10.))]
                                         for i in indices], dtype=torch.float32)
    return result


def coordinate_loss(prediction, batch):
    points = prediction.points
    batch_size, heads, horizon, _ = points.shape
    # 无资格头完全屏蔽，不能把失败轨迹作为坐标或停止正标签。
    mask = batch["mask"] * batch["eligible"][..., None]
    flat_points = points.reshape(batch_size * heads, horizon, 3)
    flat_target = batch["points"].reshape(batch_size * heads, horizon, 3)
    flat_mask = mask.reshape(batch_size * heads, horizon)
    loss = variable_loss_fn(flat_points, prediction.stop_logits.reshape(batch_size * heads, horizon),
                            flat_target, flat_mask,
                            stop_weight=.2, balance_stop=True,
                            stop_target_mode="cumulative", yaw_error_mode="wrapped")
    qualified = flat_mask.sum(1) > 0
    if qualified.any():
        # 沿用已冻结主模型的末段/末点权重，不能仅看平均坐标拟合。
        loss = loss + .5 * endpoint_alignment_loss(flat_points[qualified], flat_target[qualified],
            flat_mask[qualified], tail_points=8, yaw_error_mode="wrapped")
        loss = loss + terminal_pose_loss(flat_points[qualified], flat_target[qualified],
            flat_mask[qualified], yaw_weight=10., yaw_error_mode="wrapped")
    return loss


def score_loss(prediction, batch):
    return F.binary_cross_entropy_with_logits(prediction.outcome_logits, batch["outcomes"])


def configure_trainable(model, phase):
    if phase not in {"coordinates", "score"}:
        raise ValueError("训练阶段必须为coordinates或score")
    for name, parameter in model.named_parameters():
        scoring = name.startswith(SCORE_PREFIXES)
        parameter.requires_grad_(scoring if phase == "score" else not scoring)
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
