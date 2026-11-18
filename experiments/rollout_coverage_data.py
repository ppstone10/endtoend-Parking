"""训练域沿程监督：复用既有标签后缀，在新车体位姿重新感知。"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

import numpy as np

from dataset import DatasetGenerator, build_task_components
from dataset.generator import TrainingSample
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from interfaces import Trajectory, VehicleState
from training.reporting import atomic_write_json


FOCUS_SCENES = ("S6_loading_face", "S8_weigh_station")


def select_training_cohort(metadata):
    original, recovery = defaultdict(list), defaultdict(list)
    for index, item in enumerate(metadata):
        (recovery if item.get("recovery") else original)[item["scene_name"]].append(index)
    sources = [i for scene in FOCUS_SCENES for i in original[scene][:4]]
    evaluation = [i for scene in sorted(original)
                  for i in (original[scene][4:8] if scene in FOCUS_SCENES else original[scene][8:10])]
    if len(sources) != 8 or len(evaluation) != 18:
        raise ValueError("训练源不符合固定七场景/八父任务/十八评测契约")
    excluded = {metadata[i]["task_id"] for i in evaluation}
    replay = []
    for scene in sorted(original):
        replay.extend([i for i in original[scene] if metadata[i]["task_id"] not in excluded][:8])
        replay.extend([i for i in recovery[scene] if metadata[i]["task_id"] not in excluded][:2])
    if any(metadata[i]["task_id"] in excluded for i in sources + replay):
        raise ValueError("评测父任务进入本轮拟合")
    return dict(sources=sources, evaluation=evaluation, replay=replay)


def suffix_state(points, initial, offset, dt):
    """沿标签的前一运动段恢复当前v/omega，保留正倒车符号。"""
    points = np.asarray(points)
    if (not np.isfinite(dt) or dt <= 0 or not 0 <= offset < len(points)
            or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()):
        raise ValueError("无效后缀状态输入")
    if offset == 0:
        return VehicleState.from_array(initial.to_array().copy())
    before, current = points[offset-1], points[offset]
    delta = current[:2] - before[:2]
    angle = np.arctan2(np.sin(current[2]-before[2]), np.cos(current[2]-before[2]))
    yaw_mid = before[2] + angle / 2
    speed = float(delta @ np.array([np.cos(yaw_mid), np.sin(yaw_mid)]) / dt)
    return VehicleState(*map(float, current), speed, float(angle / dt))


def suffix_offsets(points, goal, tol_pos, tol_yaw, count=8):
    points = np.asarray(points)
    distance = np.linalg.norm(points[:, :2] - [goal.x, goal.y], axis=1)
    yaw_error = np.abs(np.arctan2(np.sin(points[:, 2]-goal.yaw), np.cos(points[:, 2]-goal.yaw)))
    valid = np.flatnonzero((distance >= tol_pos) | (yaw_error >= tol_yaw))
    valid = valid[valid < len(points)-1]
    if len(valid) < count or valid[0] != 0:
        raise ValueError("标签没有足够的未到达沿程状态")
    return valid[np.round(np.linspace(0, len(valid)-1, count)).astype(int)].tolist()


def subset_dataset(data, indices):
    selected = {key: np.asarray(data[key])[indices]
                for key in ("bevs", "goals", "states", "trajs", "masks")}
    selected.update(dt=data["dt"], bev_meta=data["bev_meta"], schema_version=2,
                    task_meta=[data["task_meta"][i] for i in indices])
    return selected


def build_focus_datasets(data, manifest, vehicle, model_config, cohort, output, budget, source_sha256):
    dt = float(np.asarray(data["dt"]).reshape(-1)[0])
    samples = {"control": [], "coverage": []}
    audits = []
    for index in cohort["sources"]:
        budget.check()
        metadata = data["task_meta"][index]
        restored = reconstruct_dataset_task(metadata, root_seed=manifest["seed"], vehicle=vehicle)
        points = data["trajs"][index, :int(data["masks"][index].sum())]
        initial = VehicleState.from_array(data["states"][index])
        offsets = suffix_offsets(points, restored.goal, restored.tol_pos, restored.tol_yaw)
        for arm in samples:
            planner, pipeline = build_task_components(restored.task, vehicle, model_config=model_config)
            pipeline.set_target_goals([restored.goal])
            for paired_offset in offsets:
                budget.check()
                offset = paired_offset if arm == "coverage" else 0
                state = suffix_state(points, initial, offset, dt)
                trajectory = Trajectory(points[offset:].copy(), dt)
                feasibility, _ = DatasetGenerator._audit_feasibility(planner, trajectory, state, restored.goal)
                if not feasibility.feasible:
                    raise ValueError(f"任务{index}偏移{offset}后缀不可行：{feasibility.to_metadata()}")
                bev = pipeline.capture_bev(state.x, state.y, state.yaw)
                item_meta = deepcopy(metadata)
                item_meta["coverage"] = dict(schema_version=1, arm=arm, source_dataset_index=index,
                    source_task_id=metadata["task_id"], source_sha256=source_sha256,
                    offset=offset, paired_offset=paired_offset, label_policy="stored_expert_suffix",
                    perception_policy="recaptured_at_suffix_state", state_policy="previous_label_segment")
                samples[arm].append(TrainingSample(bev, restored.goal, state, trajectory, item_meta))
                audits.append(dict(arm=arm, index=index, offset=offset, length=len(trajectory.points),
                    distance=float(np.hypot(state.x-restored.goal.x, state.y-restored.goal.y)),
                    v=state.v, omega=state.omega, feasibility=feasibility.to_metadata()))
        print(f"coverage data parent {index}: {len(offsets)} paired samples", flush=True)
    for arm, values in samples.items():
        DatasetGenerator().save(values, output / f"{arm}-focus.npz")
    atomic_write_json(output / "sample-audits.json", audits)
    return {arm: DatasetGenerator.load(output / f"{arm}-focus.npz") for arm in samples}
