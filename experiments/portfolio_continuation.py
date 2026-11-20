"""同一感知与控制状态出发的候选闭环后缀对照。"""

import argparse
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256 as digest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator, build_task_components
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_mpc_retry as retry
from experiments import portfolio_previous_reference as previous
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.candidate_portfolio_study import TRAIN
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from interfaces import VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import ClosedLoopEngine, TerminalChecker
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


BASE = full.ROOT / "portfolio-mpc-handoff-nominal-preview-full-20261118"
CASES = full.ROOT / "portfolio-s4-direction-20261119/result.json"
TRAIN_SCENES = {"S1_": 4, "S3_": 4, "S4_": 10, "S6_": 4, "S8_": 6}


@dataclass
class Snapshot:
    step: int
    state: VehicleState
    mpc: handoff.NominalPreviewMPC
    pipeline: object
    bev: object
    arm: str
    selected: object
    previous_allowed: bool


class RecordingSource(handoff.NominalPreviewSource):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.snapshots = []

    def next_trajectory(self, state):
        capture = self.sensor_pipeline.capture_bev
        recorded = []
        counts = self.counts.copy()
        previous_allowed = self.mpc._progress_traj is not None and not self.used_previous

        def record(*args):
            recorded.append(capture(*args))
            return recorded[-1]

        with patch.object(self.sensor_pipeline, "capture_bev", new=record):
            path, ms = super().next_trajectory(state)
        bev, = recorded
        arm, = self.counts - counts
        step = self.mpc.search_counts["solves"]
        self.snapshots.append(Snapshot(step, state, deepcopy(self.mpc), deepcopy(self.sensor_pipeline),
                                       bev, arm, path, previous_allowed))
        return path, ms


class FirstCandidateSource(handoff.NominalPreviewSource):
    first = None

    def next_trajectory(self, state):
        if self.first is None:
            return super().next_trajectory(state)
        self.budget.check()
        arm, candidate = self.first
        self.first = None
        self.used_previous = arm == "previous"
        return self.mpc._progress_traj if self.used_previous else candidate, 0.


def candidate_features(snapshot, models, goal, vehicle):
    returns = short.occupied_in_world(snapshot.bev, snapshot.state)
    paths = {arm: short.predict_global(model, snapshot.bev, snapshot.state, goal)
             for arm, model in zip(short.ARMS, models, strict=True)}
    if snapshot.previous_allowed:
        paths["previous"] = snapshot.mpc._progress_traj
    np.testing.assert_array_equal(paths[snapshot.arm].points, snapshot.selected.points)
    features = []
    with patch.object(snapshot.mpc, "nominal_preview", True):
        for arm, path in paths.items():
            poses = previous.preview_retained(snapshot.mpc, snapshot.state) if arm == "previous" else (
                short.preview_candidate(snapshot.mpc, snapshot.state, path))
            features.append(short.risk_features(returns, poses, goal, path, vehicle.length, vehicle.width))
    return paths, np.stack(features)


def branch(snapshot, arm, candidate, models, head, goal, vehicle, engine_args, budget, steps):
    mpc = deepcopy(snapshot.mpc)
    source = FirstCandidateSource(deepcopy(snapshot.pipeline), models, budget, mpc, head, vehicle,
                                  trigger=.65, gap=.35, capture=False)
    source.first = (arm, candidate)
    # The original engine resets twice. The branch starts with the captured progress and warm start.
    with patch.object(mpc, "reset", lambda: None):
        engine = ClosedLoopEngine(mpc=mpc, source=source, max_steps=steps, **engine_args)
        return engine.run(snapshot.state, goal)


def summarize(result, start, goal):
    positions = result.record.states
    origin = np.hypot(start.x - goal.x, start.y - goal.y)
    return dict(success=bool(result.success), collision=bool(result.collision), steps=result.steps,
                failure=result.failure, hit10=bool(result.collision and result.steps <= 10),
                hit30=bool(result.collision and result.steps <= 30),
                progress30=float(origin - np.hypot(positions[min(30, len(positions)) - 1].x - goal.x,
                                                    positions[min(30, len(positions)) - 1].y - goal.y)))


def replay_task(index, data, manifest, vehicle, models, head, protocol, trial_steps, budget, expected=None):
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
    source = RecordingSource(pipeline, models, budget, mpc, head, vehicle, trigger=.65, gap=.35, capture=False)
    engine = ClosedLoopEngine(mpc=mpc, source=source, max_steps=protocol["max_steps"], **args)
    original = engine.run(VehicleState.from_array(data["states"][index]), task.goal)
    if expected is not None:
        assert all(getattr(original, k) == expected[k] for k in (
            "success", "collision", "steps", "failure", "final_pos_err", "final_yaw_err"))
        assert dict(source.counts) == expected["portfolio_counts"] and dict(mpc.search_counts) == expected["mpc_search"]
    if trial_steps is None:
        last = source.snapshots[-1].step
        prior = max(0, last - 20) if original.collision else source.snapshots[len(source.snapshots) // 2].step
        trial_steps = {prior, max(0, last - 10)}
    frames = []
    for snapshot in source.snapshots:
        if snapshot.step not in trial_steps:
            continue
        budget.check()
        paths, features = candidate_features(snapshot, models, task.goal, vehicle)
        scores = short.probabilities(*head, features)
        remaining = protocol["max_steps"] - snapshot.step
        steps = remaining if expected is not None else min(30, remaining)
        candidates = []
        for arm, path, feature, score in zip(paths, paths.values(), features, scores, strict=True):
            budget.check()
            result = branch(snapshot, arm, path, models, head, task.goal, vehicle, args, budget, steps)
            if arm == snapshot.arm:
                n = min(steps, original.steps - snapshot.step)
                left = original.record.states[snapshot.step:snapshot.step + n]
                np.testing.assert_array_equal([s.to_array() for s in result.record.states], [s.to_array() for s in left])
                if expected is not None:
                    assert result.success == original.success and result.failure == original.failure
            candidates.append(dict(arm=arm, features=feature.tolist(), score=float(score),
                                   **summarize(result, snapshot.state, task.goal)))
        frames.append(dict(step=snapshot.step, selected=snapshot.arm, candidates=candidates))
    if {f["step"] for f in frames} != set(trial_steps):
        raise ValueError(f"回放检查点缺失：{index}")
    return dict(index=index, task_id=meta["task_id"], scene=meta["scene_name"],
                collision=bool(original.collision), success=bool(original.success), frames=frames)


def run(output, scope, resume):
    frozen = paired.read(BASE / "plan.json")
    protocol = frozen["protocol"]
    expected = full.by_index(paired.read(BASE / "report.json")["episodes"])
    path = Path(protocol["data"]) if scope == "oracle" else TRAIN
    data, manifest = DatasetGenerator.load(path), load_dataset_manifest(path)
    if scope == "oracle":
        samples = paired.read(CASES)["rows"]
        selected = [r for r in samples if r["collision"]]
        windows = {r["index"]: [w["step"] for w in r["probe_windows"] if w["step"] >=
                               r["probe_windows"][-1]["step"] - 30 or (r["index"] == 34 and w["step"] == 160)]
                   for r in selected}
    else:
        windows = {}
        validation_ids = {r["meta"]["task_id"] for r in expected.values()}
        for scene, count in TRAIN_SCENES.items():
            pool = [i for i, row in enumerate(data["task_meta"]) if row["scene_name"].startswith(scene)
                    and row["task_id"] not in validation_ids and "recovery" not in row]
            ids = sorted(pool, key=lambda i: digest(("continuation-v1|" + data["task_meta"][i]["task_id"]).encode()).hexdigest())[:count]
            assert len(ids) == count
            windows.update({i: None for i in ids})
    hashes = dict(frozen["hashes"])
    for item in (path, path.with_name("manifest.json"), Path(__file__), BASE / "plan.json", BASE / "report.json", CASES):
        hashes[str(item.resolve())] = short.sha256(item)
    plan = dict(scope=scope, indices=list(windows), checkpoints={str(i): w for i, w in windows.items()}, hashes=hashes)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        plan_path = output / "plan.json"
        if plan_path.exists() and paired.read(plan_path) != plan:
            raise ValueError("恢复计划变化")
        assert all(short.sha256(Path(name)) == value for name, value in hashes.items())
        if not plan_path.exists():
            atomic_write_json(plan_path, plan)
        progress = output / "execution.json"
        used = paired.read(progress)["active_elapsed_seconds"] if progress.exists() else 0.
        budget = full.EvaluationBudget(1300 if scope == "oracle" else 1000, used, output)
        store = ExplorationStore(output, lambda: None, budget)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent = short.load_model_checkpoint(protocol["checkpoint"]).model
        models = {"position": parent, "reflection": short.ReflectedPredictor(parent)}
        models.update({name: short.load_model_checkpoint(short.MODELS[name]).model for name in short.ARMS if name not in models})
        predictors, head = [models[name] for name in short.ARMS], short.load_head(full.HEAD)
        for index, checkpoints in windows.items():
            row, _ = store.execute(f"task-{index}", lambda _: replay_task(index, data, manifest, vehicle,
                predictors, head, protocol, checkpoints, budget, expected[index] if scope == "oracle" else None))
            print(index, row["scene"], row["collision"], sum(c["success"] for f in row["frames"] for c in f["candidates"]), flush=True)
        rows = [verify_unit(output / "units" / f"task-{i}")[0] for i in windows]
        assert all(short.sha256(Path(name)) == value for name, value in hashes.items())
        atomic_write_json(output / "report.json", dict(status="completed", elapsed_seconds=budget.elapsed(), tasks=rows,
            recovered=[r["index"] for r in rows if r["collision"] and any(c["success"] for f in r["frames"] for c in f["candidates"])]))
        budget.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("oracle", "train"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.scope, args.resume)
