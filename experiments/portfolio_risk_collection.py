"""为同状态候选风险评分生成感知特征和离线扫掠标签。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dataset import DatasetGenerator, build_task_components
from experiments import candidate_portfolio_context as context
from experiments import candidate_portfolio_study as portfolio
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationBudget, ExplorationStore, exploration_lock
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.portfolio_risk_features import occupied_in_world, preview_candidate, risk_features
from experiments.reflected_prediction import ReflectedPredictor
from interfaces import VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import NetworkSource, TerminalChecker
from scripts.preflight_spatial_encoding import sha256
from sim import DifferentialDriveModel, VehicleConfig
from training.checkpoint import load_model_checkpoint
from training.reporting import atomic_write_json


ARMS = ("position", "reflection", "position_short", "continued", "no_position")


def frame_selection(engine, original):
    frames = engine.contexts
    first = next((i for i, hit in enumerate(engine.margin_violations) if hit), None)
    last = frames[-1].step
    offsets = {0, last, max(0, last - 10), original.steps // 3, 2 * original.steps // 3}
    if first is not None:
        offsets.add(first)
    picked = {max(frame.step for frame in frames if frame.step <= offset) for offset in offsets}
    return [frame for frame in frames if frame.step in picked]


def collect_task(index, data, manifest, vehicle, models, budget):
    task = reconstruct_dataset_task(data["task_meta"][index], root_seed=int(manifest["seed"]), vehicle=vehicle)
    base = models["position"]
    planner, pipeline = build_task_components(task.task, vehicle, model_config=base.model_config)
    checker = RectangleFootprintCollisionChecker(task.task.scene.env,
        vehicle_length=vehicle.length, vehicle_width=vehicle.width, collision_margin=0.,
        resolution=vehicle.collision_check_resolution)
    engine = context.ObservedParent(
        mpc=FutureReferenceMPC(dt=.1, horizon=10, seed=index, **vehicle.mpc_kwargs()),
        source=NetworkSource(pipeline, base.model), max_steps=600, replan_every=10,
        vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
        terminal=TerminalChecker(task.tol_pos, task.tol_yaw), env=task.task.scene.env,
        collision_checker=checker, planning_checker=planner._collision_checker,
        **vehicle.collision_kwargs())
    engine.budget = budget
    baseline = engine.run(VehicleState.from_array(data["states"][index]), task.goal)
    actual, _ = context.record_arrays(baseline)
    rows = []
    for frame in frame_selection(engine, baseline):
        budget.check()
        returns = occupied_in_world(frame.bev, frame.state)
        candidates = []
        for arm in ARMS:
            if arm == "position":
                path = frame.parent_trajectory
            else:
                predictor = ReflectedPredictor(base.model) if arm == "reflection" else models[arm].model
                path = context.predict_global(predictor, frame.bev, frame.state, task.goal)
            poses = preview_candidate(frame.mpc, frame.state, path)
            if arm == "position":
                original = actual[frame.step:frame.step + 10, :3]
                np.testing.assert_allclose(poses[1:len(original) + 1], original, atol=1e-9, rtol=0)
            hit = next((i for i, (a, b) in enumerate(zip(poses[:-1], poses[1:]))
                        if not checker.swept_segment_free(a, b)), None)
            features = risk_features(returns, poses, task.goal, path, vehicle.length, vehicle.width)
            candidates.append(dict(arm=arm, features=features.tolist(), hit_step=hit))
        rows.append(dict(step=frame.step, candidates=candidates))
    return dict(index=index, task_id=task.task.task_id, scene=task.task.scene_name,
                baseline_collision=bool(baseline.collision), rows=rows)


def run(output, per_scene, seconds, resume):
    if not 1 <= per_scene <= 8 or not 0 < seconds <= 900:
        raise ValueError("每场景1～8任务，单轮活动预算不超过900秒")
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        execution = output / "execution.json"
        used = portfolio.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = ExplorationBudget(seconds, used=used, progress_path=execution)
        data = DatasetGenerator.load(portfolio.TRAIN)
        manifest = load_dataset_manifest(portfolio.TRAIN)
        indices = portfolio.task_indices(data["task_meta"], per_scene)
        paths = {arm: portfolio.MODELS[arm] for arm in ARMS if arm != "reflection"}
        sources = [portfolio.TRAIN, *paths.values(), Path(__file__), Path(context.__file__),
                   *(Path("experiments") / f"{name}.py" for name in (
                       "portfolio_risk_features", "candidate_portfolio_study", "reflected_prediction",
                       "future_reference_mpc", "exploration_store")),
                   Path("controller/mpc.py"), Path("runtime/engine.py")]
        hashes = {str(path): sha256(path) for path in sources}
        plan = dict(hashes=hashes, indices=indices, arms=list(ARMS), manifest=manifest, seconds=seconds)
        plan_path = output / "plan.json"
        if plan_path.exists():
            if portfolio.read(plan_path) != plan:
                raise ValueError("风险采集的恢复计划变化")
        else:
            atomic_write_json(plan_path, plan)
        stats = {name: Path(name).stat() for name in hashes}

        def verify():
            for name, old in stats.items():
                actual = Path(name).stat()
                if (actual.st_size, actual.st_mtime_ns) != (old.st_size, old.st_mtime_ns):
                    raise ValueError(f"执行时输入变化：{name}")

        store = ExplorationStore(output, verify, budget)
        models = {arm: load_model_checkpoint(path) for arm, path in paths.items()}
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        tasks = []
        for index in indices:
            payload, _ = store.execute(f"task-{index}", lambda _: collect_task(
                index, data, manifest, vehicle, models, budget))
            tasks.append(payload)
        atomic_write_json(output / "data.json", dict(status="completed", tasks=tasks,
            source_plan_sha256=sha256(plan_path), active_seconds=budget.elapsed()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-scene", type=int, default=6)
    parser.add_argument("--seconds", type=float, default=750)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.per_scene, args.seconds, args.resume)
