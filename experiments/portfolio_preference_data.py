"""采集同一车辆与感知状态下保留或替换候选的完整闭环结果。"""

import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator, build_task_components
from experiments import portfolio_continuation as replay
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_previous_reference as previous
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from interfaces import VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import ClosedLoopEngine, TerminalChecker
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


ARCHIVE = full.ROOT / "portfolio-arrival-labels-20261119"
COLLECTION_LIMIT = 1850


def goal_features(points, goal):
    """用四个沿程点表示相对目标位姿，周期角度保留正余弦。"""
    samples = points[np.linspace(0, len(points) - 1, 4, dtype=int)]
    dx = samples[:, 0] - goal.x
    dy = samples[:, 1] - goal.y
    yaw = samples[:, 2] - goal.yaw
    c, s = np.cos(goal.yaw), np.sin(goal.yaw)
    longitudinal = np.clip(dx * c + dy * s, -20., 20.)
    lateral = np.clip(-dx * s + dy * c, -20., 20.)
    return np.column_stack((longitudinal, lateral, np.cos(yaw), np.sin(yaw))).astype(np.float32).ravel()


def candidate_options(snapshot, models, head, goal, vehicle):
    paths = {snapshot.arm: snapshot.selected}
    for arm, model in zip(short.ARMS, models, strict=True):
        if arm != snapshot.arm:
            paths[arm] = short.predict_global(model, snapshot.bev, snapshot.state, goal)
    if snapshot.previous_allowed and "previous" not in paths:
        paths["previous"] = snapshot.mpc._progress_traj
    returns = short.occupied_in_world(snapshot.bev, snapshot.state)
    rows = []
    with patch.object(snapshot.mpc, "nominal_preview", True):
        for arm, path in paths.items():
            if arm == "previous":
                poses = previous.preview_retained(snapshot.mpc, snapshot.state)
                points = snapshot.mpc._aligned_cache[snapshot.mpc._progress_idx:]
            else:
                poses = short.preview_candidate(snapshot.mpc, snapshot.state, path)
                points = path.points
            features = short.risk_features(returns, poses, goal, path, vehicle.length, vehicle.width)
            score = short.probabilities(*head, features[None])[0]
            rows.append(dict(arm=arm, features=features.tolist(), score=float(score),
                             goal_features=goal_features(points, goal).tolist()))
    return paths, rows


def sample_steps(steps, archived_step):
    """保留旧时点，尽量加入起步及另一处沿程时点。"""
    selected = {archived_step, steps[0]}
    for step in (steps[len(steps) // 2], steps[-1], *steps):
        if len(selected) >= 3:
            break
        selected.add(step)
    return sorted(selected)


def load_models(protocol):
    parent = short.load_model_checkpoint(protocol["checkpoint"]).model
    models = {"position": parent, "reflection": short.ReflectedPredictor(parent)}
    models.update({arm: short.load_model_checkpoint(short.MODELS[arm]).model for arm in short.ARMS if arm not in models})
    return parent, [models[arm] for arm in short.ARMS], short.load_head(full.HEAD)


def collect_task(archived, data, manifest, vehicle, models, head, protocol, budget):
    index = archived["index"]
    meta = data["task_meta"][index]
    task = reconstruct_dataset_task(meta, root_seed=int(manifest["seed"]), vehicle=vehicle)
    _, pipeline = build_task_components(task.task, vehicle, model_config=protocol["model_config"])
    env = task.task.scene.env
    args = dict(vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
                terminal=TerminalChecker(task.tol_pos, task.tol_yaw), env=env,
                replan_every=protocol["replan_every"], **vehicle.collision_kwargs(),
                collision_checker=RectangleFootprintCollisionChecker(env, vehicle_length=vehicle.length,
                    vehicle_width=vehicle.width, collision_margin=0., resolution=vehicle.collision_check_resolution))
    mpc = handoff.NominalPreviewMPC(dt=.1, horizon=10, seed=protocol["control_seed"] + index, **vehicle.mpc_kwargs())
    source = replay.RecordingSource(pipeline, models, budget, mpc, head, vehicle, trigger=.65, gap=.35, capture=False)
    engine = ClosedLoopEngine(mpc=mpc, source=source, max_steps=protocol["max_steps"], **args)
    original = engine.run(VehicleState.from_array(data["states"][index]), task.goal)
    old, = archived["frames"]
    assert original.success == archived["success"]
    snapshots = {s.step: s for s in source.snapshots}
    frames = []
    for step in sample_steps(list(snapshots), old["step"]):
        budget.check()
        snapshot = snapshots[step]
        paths, options = candidate_options(snapshot, models, head, task.goal, vehicle)
        if step == old["step"]:
            labels = {candidate["arm"]: candidate for candidate in old["candidates"]}
            assert set(labels) == set(paths) and old["selected"] == snapshot.arm
            assert labels[snapshot.arm]["steps"] + step == original.steps
            assert labels[snapshot.arm]["failure"] == original.failure
            for option in options:
                label = labels[option["arm"]]
                np.testing.assert_array_equal(label["features"], option["features"])
                assert abs(label["score"] - option["score"]) < 1e-6
                option.update({key: label[key] for key in ("success", "collision", "steps", "failure")})
        else:
            for option in options:
                arm = option["arm"]
                branch = replay.branch(snapshot, arm, paths[arm], models, head, task.goal, vehicle,
                                       args, budget, protocol["max_steps"] - step)
                if arm == snapshot.arm:
                    np.testing.assert_array_equal([s.to_array() for s in branch.record.states],
                                                  [s.to_array() for s in original.record.states[step:]])
                    assert (branch.success, branch.failure) == (original.success, original.failure)
                option.update(success=bool(branch.success), collision=bool(branch.collision),
                              steps=branch.steps, failure=branch.failure)
        frames.append(dict(step=step, selected=snapshot.arm, candidates=options, reused=step == old["step"]))
    return dict(index=index, task_id=meta["task_id"], scene=meta["scene_name"],
                success=bool(original.success), frames=frames)


def collect(output, resume, stop_after=None):
    base_plan = paired.read(replay.BASE / "plan.json")
    protocol = base_plan["protocol"]
    archive_path = ARCHIVE / "report.json"
    archive_plan = paired.read(ARCHIVE / "plan.json")
    archive = paired.read(archive_path)
    baseline = paired.read(replay.BASE / "report.json")
    data, manifest = DatasetGenerator.load(replay.TRAIN), load_dataset_manifest(replay.TRAIN)
    validation = {row["meta"]["task_id"] for row in baseline["episodes"]}
    assert archive_plan["scope"] == "train_arrival" and archive["status"] == "completed"
    tasks = sorted(archive["tasks"], key=lambda t: sha256(t["task_id"].encode()).hexdigest())
    assert len({t["task_id"] for t in tasks}) == len(tasks) == 36
    assert all(t["task_id"] == data["task_meta"][t["index"]]["task_id"] and t["task_id"] not in validation for t in tasks)
    assert all(verify_unit(ARCHIVE / "units" / f"task-{t['index']}")[0] == t for t in tasks)
    hashes = {**base_plan["hashes"], **archive_plan["hashes"]}
    for path in (Path(__file__), archive_path, ARCHIVE / "plan.json", replay.BASE / "report.json", replay.BASE / "plan.json"):
        hashes[str(path.resolve())] = short.sha256(path)
    plan = dict(scope="train_preference", indices=[t["index"] for t in tasks],
                hashes=hashes, protocol=protocol, budget=COLLECTION_LIMIT)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        path = output / "plan.json"
        if path.exists() and paired.read(path) != plan:
            raise ValueError("恢复计划变化")
        assert all(short.sha256(Path(item)) == value for item, value in hashes.items())
        if not path.exists():
            atomic_write_json(path, plan)
        execution = output / "execution.json"
        used = paired.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = full.EvaluationBudget(COLLECTION_LIMIT, used, output)
        store = ExplorationStore(output, lambda: None, budget)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        _, models, head = load_models(protocol)
        chosen = tasks if stop_after is None else tasks[:stop_after]
        for t in chosen:
            store.execute(f"task-{t['index']}", lambda _: collect_task(
                t, data, manifest, vehicle, models, head, protocol, budget))
        if len(chosen) == len(tasks):
            rows = [verify_unit(output / "units" / f"task-{i}")[0] for i in plan["indices"]]
            assert all(short.sha256(Path(item)) == value for item, value in hashes.items())
            atomic_write_json(output / "report.json", dict(status="completed", tasks=rows, elapsed_seconds=budget.elapsed()))
        budget.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, choices=range(1, 37), metavar="N")
    args = parser.parse_args()
    torch.set_num_threads(1)
    collect(args.output, args.resume, args.stop_after)
