"""等剂量解码器短训及原生停止的开环核验。"""

from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch

from dataset.feasibility import audit_trajectory_feasibility
from experiments.kinematic_prefix_probe import parent_id
from experiments.kinematic_trajectory import project_points, project_prediction
from model.network import terminal_pose_loss, variable_loss_fn
from training.data import to_local


def select_training_indices(metadata, held_parents):
    pools = defaultdict(list)
    for i, meta in enumerate(metadata):
        if parent_id(meta) not in held_parents:
            pools[meta["scene_name"], "recovery" in meta].append(i)
    selected = []
    for (_, recovery), pool in sorted(pools.items()):
        count = min(16 if recovery else 32, len(pool))
        selected.extend(pool[j] for j in np.linspace(0, len(pool) - 1, count, dtype=int))
    return selected


@torch.no_grad()
def cache_examples(model, dataset, indices, budget):
    """冻结编码器，只缓存实际输入特征与有掩码的完整标签。"""
    contexts, goals = [], []
    targets = np.zeros((len(indices), model.max_horizon, 3), dtype=np.float32)
    masks = np.zeros(targets.shape[:2], dtype=np.float32)
    for ordinal, index in enumerate(indices):
        budget.check()
        state = dataset["states"][index]
        goal = to_local(dataset["goals"][index:index + 1], *state[:3])
        inputs = (torch.as_tensor(dataset["bevs"][index:index + 1], dtype=torch.float32),
                  torch.from_numpy(goal), torch.as_tensor(state[None, 3:5], dtype=torch.float32))
        contexts.append(model._context(*inputs))
        goals.append(goal[0])
        length = int(dataset["masks"][index].sum())
        if not 2 <= length <= model.max_horizon:
            raise ValueError(f"无效教师长度 {length}，索引 {index}")
        targets[ordinal, :length] = to_local(dataset["trajs"][index, :length], *state[:3])
        masks[ordinal, :length] = 1
    return torch.cat(contexts), torch.from_numpy(targets), torch.from_numpy(masks), torch.as_tensor(np.stack(goals))


def fit_decoder(parent, examples, schedule, vehicle, budget, projected):
    decoder = deepcopy(parent.decoder).train()
    optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-4)
    contexts, targets, masks, _ = examples
    limits = vehicle["max_v"], vehicle["max_omega"]
    losses = []
    for step, selection in enumerate(schedule, 1):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        # 自由反馈让两臂与闭环使用同一自回归条件。
        prediction = decoder(contexts[selection])
        if projected:
            prediction = project_prediction(prediction, parent.dt, limits)
        target, mask = targets[selection], masks[selection]
        loss = variable_loss_fn(
            prediction.points, prediction.stop_logits, target, mask,
            stop_weight=.2, stop_target_mode="cumulative", balance_stop=False,
            yaw_error_mode="wrapped")
        loss = loss + .5 * terminal_pose_loss(
            prediction.points, target, mask, yaw_weight=1., yaw_error_mode="wrapped")
        if not torch.isfinite(loss):
            raise ValueError("非有限轨迹损失")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 20 == 0 or step == len(schedule):
            print("kinematic" if projected else "positions", "fit", step, len(schedule),
                  round(losses[-1], 5), flush=True)
    return decoder.eval(), losses


@torch.no_grad()
def evaluate_paths(parent, decoder, examples, metadata, vehicle, budget, projected):
    contexts, targets, masks, goals = examples
    dt = parent.dt
    limits = vehicle["max_v"], vehicle["max_omega"]
    rows = []
    for ordinal, (context, target, mask, goal, meta) in enumerate(
            zip(contexts, targets, masks, goals, metadata, strict=True)):
        budget.check()
        prediction = decoder(context.unsqueeze(0))
        if projected:
            prediction = project_prediction(prediction, dt, limits)
        crossings = torch.where(prediction.stop_logits[0].sigmoid() >= parent.stop_threshold)[0]
        length = int(crossings[0]) + 1 if len(crossings) else parent.max_horizon
        actual = prediction.points[0, :length].numpy()
        expected_length = int(mask.sum())
        useful_length = min(length, expected_length)
        pos_error = float(np.linalg.norm(actual[-1, :2] - goal[:2].numpy()))
        yaw_delta = float(actual[-1, 2] - goal[2])
        yaw_error = abs(float(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta))))
        tol = meta["dataset"]["selected_goal"]
        report = audit_trajectory_feasibility(
            actual if length > 1 else np.repeat(actual, 2, axis=0), dt=dt,
            max_v=limits[0], max_omega=limits[1], pose_free=None, model_metadata=vehicle,
            expected_start_pose=(0, 0, 0))
        rows.append(dict(ordinal=ordinal, length=length, teacher_length=expected_length,
            goal_pos_err_m=pos_error, goal_yaw_err_rad=yaw_error,
            goal_within_tolerance=pos_error <= tol["tol_pos"] and yaw_error <= tol["tol_yaw"],
            joint_motion_and_origin=report.feasible, motion=report.kinematically_feasible,
            start_error_m=report.start_position_error_m,
            prefix_ade_m=float(np.linalg.norm(actual[:useful_length, :2] -
                target[:useful_length, :2].numpy(), axis=1).mean())))
    return dict(rows=rows, goals_within_tolerance=sum(r["goal_within_tolerance"] for r in rows),
        feasible_and_anchored=sum(r["joint_motion_and_origin"] for r in rows),
        median_goal_pos_err_m=float(np.median([r["goal_pos_err_m"] for r in rows])),
        length_mae=float(np.mean([abs(r["length"] - r["teacher_length"]) for r in rows])))


@torch.no_grad()
def teacher_projection_error(examples, dt, vehicle):
    """把真实教师轨迹送入动作表示，测量表示本身造成的端点偏差。"""
    _, targets, masks, _ = examples
    projected = project_points(targets, dt, vehicle["max_v"], vehicle["max_omega"])
    last = masks.sum(dim=1).long() - 1
    rows = torch.arange(len(last))
    errors = (projected[rows, last, :2] - targets[rows, last, :2]).norm(dim=1)
    return {"median_m": float(errors.median()), "max_m": float(errors.max()),
            "p90_m": float(errors.quantile(.9)), "count": len(errors)}
