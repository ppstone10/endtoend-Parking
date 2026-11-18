"""可中断的同状态候选覆盖研究。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from dataset import DatasetGenerator, build_task_components
from experiments import candidate_portfolio_context as branch
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationBudget, ExplorationStore, exploration_lock
from experiments.future_reference_mpc import FutureReferenceMPC
from interfaces import VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import NetworkSource, TerminalChecker
from scripts.preflight_spatial_encoding import sha256
from sim import DifferentialDriveModel, VehicleConfig
from training.checkpoint import load_model_checkpoint
from training.reporting import atomic_write_json


BASE = Path("runs")
TRAIN = BASE / "verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz"
MODELS = {
    "position": BASE / "training/spatial-encoding-ab-20261114/position/last.pt",
    "no_position": BASE / "training/spatial-encoding-ab-20261114/control/last.pt",
    "continued": BASE / "training/recovery-sampling-ab-20261117/control/last.pt",
    "repair": BASE / "training/recovery-sampling-ab-20261117/repaired/last.pt",
    "position_short": BASE / "verification/kinematic-trajectory-short-20261118/positions.pt",
}
SCENES = ("S3_", "S4_", "S6_", "S8_")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def task_indices(metadata, per_scene):
    chosen = []
    for scene in SCENES:
        pool = [i for i, row in enumerate(metadata)
                if row["scene_name"].startswith(scene) and "recovery" not in row]
        ranked = sorted(pool, key=lambda i: hashlib.sha256(
            ("portfolio-v1|" + metadata[i]["task_id"]).encode()).hexdigest())
        chosen.extend(ranked[:per_scene])
    if len(chosen) != len(SCENES) * per_scene:
        raise ValueError("场景覆盖不足")
    return chosen


def run_case(index, data, manifest, vehicle, loaded, budget):
    meta = data["task_meta"][index]
    task = reconstruct_dataset_task(meta, root_seed=int(manifest["seed"]), vehicle=vehicle)
    parent = loaded["position"]
    planner, pipeline = build_task_components(task.task, vehicle, model_config=parent.model_config)
    actual = RectangleFootprintCollisionChecker(
        task.task.scene.env, vehicle_length=vehicle.length, vehicle_width=vehicle.width,
        collision_margin=0., resolution=vehicle.collision_check_resolution)
    common = dict(vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
                  terminal=TerminalChecker(task.tol_pos, task.tol_yaw), env=task.task.scene.env,
                  collision_checker=actual, replan_every=10, planning_checker=planner._collision_checker,
                  **vehicle.collision_kwargs())
    engine = branch.ObservedParent(
        mpc=FutureReferenceMPC(dt=.1, horizon=10, seed=index, **vehicle.mpc_kwargs()),
        source=NetworkSource(pipeline, parent.model), max_steps=600, **common)
    engine.budget = budget
    original = engine.run(VehicleState.from_array(data["states"][index]), task.goal)
    context = branch.choose_context(engine.contexts, original, engine.margin_violations)
    choices = {}
    for name, model in loaded.items():
        budget.check()
        result, margin, trajectory = branch.run_branch(
            context, model.model, task.goal, common, budget, max_steps=600 - context.step)
        if name == "position":
            branch.validate_parent_branch(original, result, context, trajectory)
        choices[name] = branch.summarize_branch(context, task.goal, result, margin, trajectory)
    return dict(
        index=index, scene=task.task.scene_name, task_id=task.task.task_id, context_step=context.step,
        parent_success=bool(original.success), parent_collision=bool(original.collision),
        source_bev=context.bev.data, source_state=context.state.to_array(),
        goal=np.array([task.goal.x, task.goal.y, task.goal.yaw]),
        margin_violations=np.asarray(engine.margin_violations), candidates=choices)


def public_row(row):
    return {**{key: row[key] for key in ("index", "scene", "task_id", "context_step",
                                        "parent_success", "parent_collision")},
            "candidates": {arm: {key: value for key, value in results.items()
                               if key not in ("states", "commands", "reference")}
                           for arm, results in row["candidates"].items()}}


def summarize(rows):
    failures = [row for row in rows if row["parent_collision"]]
    recovery = [row for row in failures if any(c["success"] for c in row["candidates"].values())]
    strict = [row for row in failures if any(c["success"] and not c["margin_steps"]
                                           for c in row["candidates"].values())]
    return dict(tasks=len(rows), parent_collisions=len(failures),
                recovered_with_any_candidate=len(recovery), recovered_with_margin=len(strict),
                parent_arrivals=sum(row["parent_success"] for row in rows),
                recorded_arrival_counts={arm: sum(row["candidates"][arm]["success"] for row in rows)
                                         for arm in MODELS})


def run(output, per_scene, seconds, resume):
    if not 1 <= per_scene <= 8 or not 0 < seconds <= 1500:
        raise ValueError("每场景1～8任务，单轮活动预算不超过1500秒")
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        execution = output / "execution.json"
        elapsed = read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = ExplorationBudget(seconds, used=elapsed, progress_path=execution)
        plan_path = output / "plan.json"
        data = DatasetGenerator.load(TRAIN)
        manifest = load_dataset_manifest(TRAIN)
        indices = task_indices(data["task_meta"], per_scene)
        sources = (TRAIN, *MODELS.values(), Path(__file__), Path(branch.__file__),
                   Path("experiments/exploration_store.py"), Path("runtime/engine.py"),
                   Path("runtime/sources.py"), Path("controller/mpc.py"),
                   Path("experiments/future_reference_mpc.py"))
        plan = dict(indices=indices, model_paths={k: str(v) for k, v in MODELS.items()},
                    task_ids=[data["task_meta"][i]["task_id"] for i in indices],
                    hashes={str(path): sha256(path) for path in sources},
                    manifest=manifest, budget_seconds=seconds, torch_version=str(torch.__version__))
        if plan_path.exists():
            if plan != read(plan_path):
                raise ValueError("恢复计划与已冻结身份不一致")
        else:
            atomic_write_json(plan_path, plan)

        # 大文件在每次启动时完整做SHA，此后用文件身份检测并发变化。
        stat = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns) for name in plan["hashes"]}

        def check_identity():
            for name, (size, timestamp) in stat.items():
                current = Path(name).stat()
                if (current.st_size, current.st_mtime_ns) != (size, timestamp):
                    raise ValueError(f"执行中输入身份变化：{name}")

        store = ExplorationStore(output, check_identity, budget)
        loaded = {name: load_model_checkpoint(path) for name, path in MODELS.items()}
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        rows = []
        try:
            for index in indices:
                payload, _ = store.execute(f"task-{index}", lambda _: run_case(
                    index, data, manifest, vehicle, loaded, budget))
                rows.append(public_row(payload))
                atomic_write_json(output / "report.json", dict(status="running", rows=rows,
                                                               summary=summarize(rows)))
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", error=str(exc), rows=rows,
                                                           summary=summarize(rows)))
            raise
        else:
            outcome = dict(status="completed", rows=rows, summary=summarize(rows), seconds=budget.elapsed())
            atomic_write_json(output / "report.json", outcome)
            print(outcome["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-scene", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=750)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.per_scene, args.seconds, args.resume)
