"""训练任务上的原生网络闭环回归，模型之外的执行条件保持一致。"""
from __future__ import annotations

import numpy as np

from controller import MPCController
from dataset import build_task_components
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from interfaces import VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import ClosedLoopEngine, NetworkSource, TerminalChecker
from sim import DifferentialDriveModel
from training.reporting import atomic_write_json


def evaluate_training_tasks(model, model_config, data, manifest, vehicle, indices, output, budget):
    output.mkdir(exist_ok=False)
    rows = []
    for index in indices:
        budget.check()
        restored = reconstruct_dataset_task(data["task_meta"][index], root_seed=manifest["seed"], vehicle=vehicle)
        _, pipeline = build_task_components(restored.task, vehicle, model_config=model_config)
        source = NetworkSource(pipeline, model)
        predict = source.next_trajectory

        def bounded_prediction(state):
            budget.check()
            return predict(state)

        source.next_trajectory = bounded_prediction
        checker = RectangleFootprintCollisionChecker(restored.task.scene.env,
            vehicle_length=vehicle.length, vehicle_width=vehicle.width,
            collision_margin=0., resolution=vehicle.collision_check_resolution)
        engine = ClosedLoopEngine(vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
            mpc=MPCController(dt=.1, horizon=10, seed=index, **vehicle.mpc_kwargs()), source=source,
            terminal=TerminalChecker(restored.tol_pos, restored.tol_yaw), env=restored.task.scene.env,
            replan_every=10, max_steps=600, collision_checker=checker, **vehicle.collision_kwargs())
        initial = VehicleState.from_array(data["states"][index])
        result = engine.run(initial, restored.goal)
        row = dict(index=index, task_id=restored.task.task_id, scene=restored.task.scene_name,
            success=result.success, collision=result.collision, failure=result.failure, steps=result.steps,
            final_pos_err=result.final_pos_err, final_yaw_err=result.final_yaw_err)
        rows.append(row)
        np.savez_compressed(output / f"episode-{index}.npz", initial=initial.to_array(),
            states=np.array([s.to_array() for s in result.record.states]),
            commands=np.array([[c.v, c.omega] for c in result.record.cmds]))
        atomic_write_json(output / "episodes.json", rows)
        print(f"{output.name} task {index}: success={result.success} collision={result.collision}", flush=True)
    return rows


def compare_training_results(baseline, control, coverage):
    mappings = [{r["index"]: r for r in rows} for rows in (baseline, control, coverage)]
    if any(len(mapping) != len(rows) for mapping, rows in zip(mappings, (baseline, control, coverage))):
        raise ValueError("重复评测任务")
    if any(set(mapping) != set(mappings[0]) for mapping in mappings):
        raise ValueError("配对任务分母不一致")
    result = {}
    for name, rows in zip(("baseline", "control", "coverage"), (baseline, control, coverage)):
        result[name] = dict(count=len(rows), success=sum(r["success"] for r in rows),
            collision=sum(r["collision"] for r in rows),
            gained=[r["index"] for r in rows if r["success"] and not mappings[0][r["index"]]["success"]],
            lost=[r["index"] for r in rows if not r["success"] and mappings[0][r["index"]]["success"]],
            s8_success=sum(r["success"] for r in rows if r["scene"] == "S8_weigh_station"))
    candidate = result["coverage"]
    result["allows_next_review"] = all(
        candidate["success"] > result[name]["success"] and candidate["collision"] < result[name]["collision"]
        and candidate["s8_success"] > result[name]["s8_success"] for name in ("baseline", "control"))
    result["qualified_for_deployment"] = False
    return result
