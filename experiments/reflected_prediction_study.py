"""固定47任务的可恢复反射候选评测。"""

import argparse
import json
from pathlib import Path

import torch

from dataset import DatasetGenerator, build_task_components
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationBudget, ExplorationStore, exploration_lock
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.future_reference_study import compare_episodes
from experiments.reflected_prediction import ReflectedPredictor
from interfaces import VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import ClosedLoopEngine, NetworkSource, TerminalChecker
from scripts.preflight_spatial_encoding import sha256
from sim import DifferentialDriveModel, VehicleConfig
from training.checkpoint import load_model_checkpoint
from training.reporting import atomic_write_json


ROOT = Path("runs/verification")
PANEL = ROOT / "future-reference-parent-20261118/seed-0-future.json"
BASES = {
    0: ROOT / "future-reference-full-20261118/seed-0-future.json",
    1: ROOT / "future-reference-parent-20261118/seed-1-future.json",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class BudgetedSource(NetworkSource):
    def __init__(self, pipeline, model, budget):
        super().__init__(pipeline, model)
        self.budget = budget

    def next_trajectory(self, state):
        self.budget.check()
        return super().next_trajectory(state)


def evaluate_case(index, data, manifest, vehicle, model, protocol, expected, budget):
    meta = data["task_meta"][index]
    task = reconstruct_dataset_task(meta, root_seed=int(manifest["seed"]), vehicle=vehicle)
    model_config = protocol["model_config"]
    _, pipeline = build_task_components(task.task, vehicle, model_config=model_config)
    checker = RectangleFootprintCollisionChecker(
        task.task.scene.env, vehicle_length=vehicle.length, vehicle_width=vehicle.width,
        collision_margin=0., resolution=vehicle.collision_check_resolution)
    start = VehicleState.from_array(data["states"][index])
    old_meta = expected["meta"]
    if (task.task.task_id, task.goal.x, task.goal.y, task.tol_pos, task.tol_yaw) != (
            old_meta["task_id"], old_meta["goal_x"], old_meta["goal_y"],
            old_meta["tol_pos"], old_meta["tol_yaw"]):
        raise ValueError("回合身份偏离归档")
    engine = ClosedLoopEngine(
        vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
        mpc=FutureReferenceMPC(dt=.1, horizon=10, seed=protocol["control_seed"] + index,
                               **vehicle.mpc_kwargs()),
        source=BudgetedSource(pipeline, model, budget), terminal=TerminalChecker(task.tol_pos, task.tol_yaw),
        env=task.task.scene.env, replan_every=protocol["replan_every"], max_steps=protocol["max_steps"],
        meta=old_meta.copy(), collision_checker=checker, **vehicle.collision_kwargs())
    result = engine.run(start, task.goal)
    return dict(meta=old_meta, success=bool(result.success), collision=bool(result.collision),
                steps=result.steps, failure=result.failure, final_pos_err=result.final_pos_err,
                final_yaw_err=result.final_yaw_err)


def quality_gate(summary):
    return (summary["baseline_collision"] - summary["collision"] >= 6
            and summary["success"] >= summary["baseline_success"]
            and all(row["success"] >= row["baseline_success"]
                    for name, row in summary["by_scene"].items()
                    if name.startswith(("S3_", "S4_", "S6_", "S8_"))))


def run(output, seed, seconds, resume):
    if not 0 < seconds <= 900:
        raise ValueError("每个固定47任务最多900秒活动预算")
    archive = read(BASES[seed])
    protocol = archive["evaluation"]
    if protocol.get("controller_variant") not in ("future",):
        raise ValueError("基线需要时间对齐MPC")
    if protocol["safety_mode"] != "none" or protocol["control_seed"] != seed:
        raise ValueError("基线必须为无干预同seed")
    indices = read(PANEL)["evaluation"]["selected_indices"]
    old = {row["meta"]["dataset_index"]: row for row in archive["episodes"]}
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        execution = output / "execution.json"
        used = read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = ExplorationBudget(seconds, used=used, progress_path=execution)
        plan_path = output / "plan.json"
        files = (BASES[seed], PANEL, Path(protocol["data"]), Path(protocol["checkpoint"]),
                 Path(__file__), Path("experiments/reflected_prediction.py"),
                 Path("experiments/future_reference_mpc.py"), Path("runtime/engine.py"),
                 Path("runtime/sources.py"), Path("controller/mpc.py"))
        hashes = {str(p): sha256(p) for p in files}
        plan = dict(hashes=hashes, indices=indices, seed=seed, budget_seconds=seconds,
                    threshold=dict(net_collision_reduction=6, preserve_arrivals=True,
                                   preserve_difficult_scene_arrivals=True))
        if plan_path.exists():
            if read(plan_path) != plan:
                raise ValueError("恢复计划身份漂移")
        else:
            atomic_write_json(plan_path, plan)
        identities = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns) for name in hashes}

        def verify_identity():
            for name, identity in identities.items():
                stat = Path(name).stat()
                if (stat.st_size, stat.st_mtime_ns) != identity:
                    raise ValueError(f"执行期间输入被改写：{name}")

        store = ExplorationStore(output, verify_identity, budget)
        data_path = Path(protocol["data"])
        data = DatasetGenerator.load(data_path)
        manifest = load_dataset_manifest(data_path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        loaded = load_model_checkpoint(protocol["checkpoint"])
        if loaded.model_config != protocol["model_config"]:
            raise ValueError("权重配置偏离基线")

        def case(index, predictor):
            return evaluate_case(index, data, manifest, vehicle, predictor, protocol, old[index], budget)

        for index in (indices[0], indices[-1]):
            original, _ = store.execute(f"native-check-{index}", lambda _: case(index, loaded.model))
            for key in ("success", "collision", "steps", "failure", "final_pos_err", "final_yaw_err"):
                if original[key] != old[index][key]:
                    raise ValueError(f"原生对照未精确复现：{index}/{key}")
        predictor = ReflectedPredictor(loaded.model)
        rows = []
        try:
            for index in indices:
                payload, _ = store.execute(f"task-{index}", lambda _: case(index, predictor))
                rows.append(payload)
                print(index, payload["success"], payload["failure"], flush=True)
                atomic_write_json(output / "progress.json", dict(completed=len(rows), count=len(indices),
                                                                 success=sum(r["success"] for r in rows),
                                                                 collision=sum(r["collision"] for r in rows)))
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", error=str(exc), episodes=rows))
            raise
        summary = compare_episodes([old[i] for i in indices], rows, indices)
        report = dict(status="completed", seed=seed, episodes=rows, comparison=summary,
                      threshold_passed=quality_gate(summary), elapsed_seconds=budget.elapsed())
        atomic_write_json(output / "report.json", report)
        print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=BASES, default=0)
    parser.add_argument("--seconds", type=float, default=650)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.seed, args.seconds, args.resume)
