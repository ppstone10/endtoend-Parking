"""修复恢复选样并复用当前感知，只重建新选入来源；不训练。"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from dataset import DatasetGenerator, build_task_components
from dataset.recovery_sampling import select_stratified_recoveries
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.component_capture import VerificationBudget
from interfaces import Trajectory, VehicleState
from scripts.preflight_spatial_encoding import sha256
from sim import VehicleConfig
from training.checkpoint import load_model_checkpoint
from training.reporting import atomic_write_json


def sample_key(metadata):
    recovery = metadata.get("recovery")
    return (("recovery", recovery["source_task_id"], int(recovery["rollout_step"])) if recovery else
            ("original", metadata["task_id"]))


def reconstruction_parent(item, current_metadata):
    """恢复标签的主导机动可能变化；场景身份由原父任务复原。"""
    recovery = item.get("recovery")
    if not recovery:
        return item
    parent = current_metadata[int(recovery["source_dataset_index"])]
    if parent.get("recovery") or parent["task_id"] != recovery["source_task_id"]:
        raise ValueError("恢复来源无法绑定原始父任务")
    return parent


def rebuild(output, seconds=900):
    if not 0 < seconds <= 1800:
        raise ValueError("重建预算须不超过1800秒")
    output.mkdir(parents=True, exist_ok=False)
    budget = VerificationBudget(seconds)
    current_path = ROOT / "runs/verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz"
    raw_path = ROOT / "data/task_dataset/v40_dagger_collision/train_with_recovery.npz"
    parent = ROOT / "runs/training/spatial-encoding-ab-20261114/position/last.pt"
    report = dict(status="running", training_performed=False, source=str(raw_path), current=str(current_path),
                  source_sha256=sha256(raw_path), current_sha256=sha256(current_path),
                  code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in
                               (Path(__file__), ROOT / "dataset/recovery_sampling.py")})
    atomic_write_json(output / "report.json", report)
    try:
        base = DatasetGenerator.load(current_path)
        manifest = load_dataset_manifest(current_path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        loaded = load_model_checkpoint(parent)
        old = {sample_key(m): i for i, m in enumerate(base["task_meta"])}
        if len(old) != len(base["task_meta"]):
            raise ValueError("当前训练集存在重复来源")
        with np.load(raw_path, allow_pickle=False) as source:
            metadata = [json.loads(str(item)) for item in source["task_meta"]]
            selected, target = select_stratified_recoveries(metadata, seed=20261018)
            if len(selected) != len(base["task_meta"]):
                raise ValueError("修复不能改变训练总量")
            fields = {name: source[name][selected] for name in ("goals", "states", "trajs", "masks")}
            if not np.array_equal(source["dt"], base["dt"]):
                raise ValueError("标签时间步长改变")
        bevs = np.empty_like(base["bevs"])
        output_meta, evidence = [], []
        for ordinal, raw_index in enumerate(selected):
            budget.check()
            item = metadata[raw_index]
            key = sample_key(item)
            if key in old:
                previous = old[key]
                n = int(fields["masks"][ordinal].sum())
                for name in ("goals", "states"):
                    if not np.array_equal(fields[name][ordinal], base[name][previous]):
                        raise ValueError(f"同来源{name}发生变化")
                if (n != int(base["masks"][previous].sum()) or not np.array_equal(
                        fields["trajs"][ordinal, :n], base["trajs"][previous, :n])):
                    raise ValueError("同来源有效标签发生变化")
                bevs[ordinal] = base["bevs"][previous]
                output_meta.append(base["task_meta"][previous])
                evidence.append(dict(source_index=raw_index, reused_index=previous))
                continue
            restored = reconstruct_dataset_task(reconstruction_parent(item, base["task_meta"]),
                                                root_seed=manifest["seed"], vehicle=vehicle)
            goal = np.array([restored.goal.x, restored.goal.y, restored.goal.yaw])
            if not np.allclose(goal, fields["goals"][ordinal], rtol=0, atol=1e-7):
                raise ValueError("恢复样本目标与原任务不一致")
            planner, pipeline = build_task_components(restored.task, vehicle, model_config=loaded.model_config)
            pipeline.set_target_goals([restored.goal])
            state = VehicleState.from_array(fields["states"][ordinal])
            n = int(fields["masks"][ordinal].sum())
            trajectory = Trajectory(fields["trajs"][ordinal, :n], float(np.asarray(base["dt"]).reshape(-1)[0]))
            audit, _ = DatasetGenerator._audit_feasibility(planner, trajectory, state, restored.goal)
            if not audit.feasible:
                raise ValueError(f"恢复标签不可行：{raw_index}")
            bev = pipeline.capture_bev(state.x, state.y, state.yaw)
            if bev.to_metadata() != base["bev_meta"]:
                raise ValueError("新感知契约与当前训练集不一致")
            bevs[ordinal] = bev.data
            updated = deepcopy(item)
            updated["dataset"]["camera"] = dict(target_channel="image",
                view_yaws_deg=list(pipeline.camera_sensor.view_yaws_deg),
                num_views=len(pipeline.camera_sensor.view_yaws_deg),
                height_m=pipeline.camera_sensor.height,
                pitch_deg=float(np.degrees(pipeline.camera_sensor.pitch)))
            output_meta.append(updated)
            evidence.append(dict(source_index=raw_index, recaptured=True, feasibility=audit.to_metadata()))
            if sum(e.get("recaptured", False) for e in evidence) % 20 == 0:
                print("recaptured", sum(e.get("recaptured", False) for e in evidence), flush=True)
        budget.check()
        atomic_write_json(output / "sample-evidence.json", evidence)
        temporary = output / "train.partial.npz"
        np.savez_compressed(temporary, schema_version=np.array(2, dtype=np.uint16),
            bev_meta=np.array(json.dumps(base["bev_meta"])),
            task_meta=np.asarray([json.dumps(m, ensure_ascii=False) for m in output_meta]),
            bevs=bevs, dt=base["dt"], **fields)
        destination = output / "train.npz"
        temporary.replace(destination)
        new_manifest = dict(manifest, samples=len(selected), partial=False, source=str(raw_path),
            source_sha256=report["source_sha256"], camera_projection="per_view_v2",
            sampling_policy="scene_stratified", sampling_seed=20261018)
        atomic_write_json(output / "manifest.json", new_manifest)
        counts = Counter(m["scene_name"] for m in output_meta if m.get("recovery"))
        report.update(status="completed", samples=len(selected), per_maneuver_target=target,
            reused=sum("reused_index" in e for e in evidence), recaptured=sum(e.get("recaptured", False) for e in evidence),
            recovery_scenes=dict(counts), output=str(destination), output_sha256=sha256(destination))
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        import time
        report["elapsed_seconds"] = time.perf_counter()-budget.started
        atomic_write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=900)
    args = parser.parse_args()
    print(json.dumps(rebuild(args.output, args.seconds), ensure_ascii=False), flush=True)
