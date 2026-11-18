"""训练域首秒表示对照，使用冻结的 position 感知特征。"""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from dataset import DatasetGenerator
from dataset.feasibility import audit_trajectory_feasibility
from experiments.component_capture import VerificationBudget
from scripts.preflight_spatial_encoding import sha256
from training.checkpoint import load_model_checkpoint
from training.data import to_local
from training.reporting import atomic_write_json


def integrate_prefix(actions, dt, limits):
    """从当前车体局部原点起步，每个动作保持两个半采样周期。"""
    velocity, turn_rate = (actions.tanh() * limits).unbind(dim=-1)
    velocity = velocity.repeat_interleave(2, dim=-1)
    turn_rate = turn_rate.repeat_interleave(2, dim=-1)
    step = dt / 2
    yaw_delta = turn_rate * step
    yaw_before = torch.cat((torch.zeros_like(yaw_delta[:, :1]), yaw_delta[:, :-1].cumsum(1)), dim=1)
    x = (velocity * yaw_before.cos() * step).cumsum(1)
    y = (velocity * yaw_before.sin() * step).cumsum(1)
    poses = torch.stack((x, y, yaw_before + yaw_delta), dim=-1)[:, 1::2]
    return torch.cat((torch.zeros_like(poses[:, :1]), poses), dim=1)


def parent_id(meta):
    recovery = meta.get("recovery")
    return recovery["source_task_id"] if recovery else meta["task_id"]


def load_features(model, data, indices, count, budget):
    features, targets = [], []
    with torch.no_grad():
        for index in indices:
            budget.check()
            state = data["states"][index]
            goal = to_local(data["goals"][index:index + 1], *state[:3])
            features.append(model._context(
                torch.from_numpy(data["bevs"][index:index + 1]), torch.from_numpy(goal),
                torch.as_tensor(state[None, 3:5], dtype=torch.float32)))
            targets.append(to_local(data["trajs"][index, :count], *state[:3]))
    return torch.cat(features), torch.as_tensor(np.stack(targets))


def fit_heads(train, holdout, dt, limits, vehicle, budget):
    train_features, train_targets = train
    holdout_features, holdout_targets = holdout
    steps = train_targets.shape[1] - 1
    results = {}
    for seed in (0, 1):
        batches = torch.randint(len(train_features), (600, 32), generator=torch.Generator().manual_seed(seed))
        results[str(seed)] = {}
        for mode in ("positions", "kinematic"):
            torch.manual_seed(seed)
            channels = 2 * steps if mode == "kinematic" else 3 * (steps + 1)
            head = nn.Sequential(nn.Linear(train_features.shape[1], 64), nn.Tanh(), nn.Linear(64, channels))
            optim = torch.optim.Adam(head.parameters(), lr=.002)

            def predict(features):
                raw = head(features)
                if mode == "kinematic":
                    return integrate_prefix(raw.reshape(-1, steps, 2), dt, limits)
                return raw.reshape(-1, steps + 1, 3)

            for selection in batches:
                budget.check()
                optim.zero_grad()
                loss = (predict(train_features[selection]) - train_targets[selection]).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("首秒拟合损失非有限")
                loss.backward()
                optim.step()
            with torch.no_grad():
                predicted = predict(holdout_features).numpy()
            truth = holdout_targets.numpy()
            motion = np.linalg.norm(predicted[:, :, :2] - truth[:, :, :2], axis=-1)
            audit = [audit_trajectory_feasibility(
                path, dt=dt, max_v=vehicle["max_v"], max_omega=vehicle["max_omega"],
                pose_free=None, model_metadata=vehicle, expected_start_pose=(0, 0, 0))
                for path in predicted]
            results[str(seed)][mode] = dict(
                prefix_ade_m=float(motion.mean()), one_second_error_m=float(motion[:, -1].mean()),
                yaw_mae_rad=float(np.abs(predicted[:, :, 2] - truth[:, :, 2]).mean()),
                feasible=sum(point.feasible for point in audit),
                active_displacement_m=float(np.linalg.norm(predicted[:, -1, :2], axis=-1).mean()),
                predictions=predicted.tolist(), head_parameters=sum(p.numel() for p in head.parameters()))
    return results


def run(data_path, weights, audit_path, output):
    output.mkdir(parents=True, exist_ok=False)
    budget = VerificationBudget(300)
    report = dict(status="running")
    try:
        data = DatasetGenerator.load(data_path)
        model = load_model_checkpoint(weights).model.eval()
        prior = json.loads(audit_path.read_text(encoding="utf-8"))
        if prior["data_sha256"] != sha256(data_path) or prior["weights_sha256"] != sha256(weights):
            raise ValueError("首秒审计输入身份漂移")
        dt = float(np.asarray(data["dt"]).item())
        count = round(1 / dt) + 1
        if not np.isclose(dt, .2) or not np.isclose(model.dt, dt):
            raise ValueError("需要0.2秒采样以对应两个0.1秒控制周期")
        holdout = [row["index"] for row in prior["rows"]]
        if len(set(holdout)) != len(holdout):
            raise ValueError("留出索引必须唯一")
        metadata = data["task_meta"]
        held_parents = {parent_id(metadata[i]) for i in holdout}
        train = []
        for scene in ("S4", "S6", "S8"):
            for recovery in (False, True):
                eligible = [i for i, meta in enumerate(metadata)
                            if meta["scene_name"].split("_")[0] == scene
                            and ("recovery" in meta) == recovery
                            and parent_id(meta) not in held_parents and data["masks"][i].sum() >= count]
                train.extend(eligible[j] for j in np.linspace(0, len(eligible) - 1, min(40, len(eligible)), dtype=int))
        if not train or any(data["masks"][i].sum() < count for i in holdout):
            raise ValueError("需要足够长的完整首秒标签")
        vehicle = metadata[holdout[0]]["dataset"]["vehicle_model"]
        if any(metadata[i]["dataset"]["vehicle_model"] != vehicle for i in train + holdout):
            raise ValueError("拟合与评测须使用同一车辆模型")
        limits = torch.tensor([vehicle["max_v"], vehicle["max_omega"]])
        report.update(train_indices=train, holdout_indices=holdout,
            train_group_counts=dict(Counter(metadata[i]["scene_name"].split("_")[0]
                + ("_recovery" if "recovery" in metadata[i] else "_original") for i in train)),
            heldout_parent_overlap=0, training_steps_per_arm=600, vehicle=vehicle,
            source_sha256=sha256(Path(__file__)), audit_sha256=sha256(audit_path),
            dataset_sha256=prior["data_sha256"], parent_weights_sha256=prior["weights_sha256"])
        atomic_write_json(output / "plan.json", report)
        train_data = load_features(model, data, train, count, budget)
        holdout_data = load_features(model, data, holdout, count, budget)
        result = fit_heads(train_data, holdout_data, dt, limits, vehicle, budget)
        report.update(status="completed", results=result, closed_loop_evaluated=False,
            target_active_displacement_m=float(holdout_data[1][:, -1, :2].norm(dim=-1).mean()))
        for seed, arms in result.items():
            for arm, metrics in arms.items():
                print(seed, arm, {k: v for k, v in metrics.items() if k != "predictions"}, flush=True)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - budget.started
        atomic_write_json(output / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.weights, args.audit, args.output)
