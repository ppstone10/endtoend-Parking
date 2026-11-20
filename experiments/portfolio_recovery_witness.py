"""离线检验#172是否存在短恢复参考；不作在线规则或成功率贡献。"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_continuation as replay
from experiments import portfolio_failure_attribution as attribution
from experiments import portfolio_preference_data as collection
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import portfolio_selective_value as selective
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from interfaces import ControlCmd, Trajectory
from planner import RectangleFootprintCollisionChecker
from runtime import TerminalChecker
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


def reference(snapshot, vehicle, v, omega):
    state = deepcopy(snapshot.state)
    model = DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    points = [state.to_array()[:3]]
    for _ in range(20):
        state = model.step(state, ControlCmd(v, omega), .1)
        points.append(state.to_array()[:3])
    return Trajectory(np.asarray(points, dtype=np.float32), .1)


def run(output, exploration):
    prior = paired.read(exploration/"report.json")
    if prior["status"] != "rejected":
        raise ValueError("此转向只用于首阶段评分拒绝后")
    source_plan = paired.read(exploration/"plan.json")
    hashes = dict(source_plan["hashes"])
    for p in (Path(__file__),exploration/"report.json",exploration/"plan.json"):
        hashes[str(p.resolve())] = short.sha256(p)
    plan = dict(index=172, controls=[[v,w] for v in (-.5,-.25,0.,.25,.5)
                                   for w in (-.3,-.15,0.,.15,.3)],
                horizon_steps=20, execution_before_replan=10, hashes=hashes,
                scope="offline_feasibility_only", budget_seconds=5400)
    output.mkdir(parents=True,exist_ok=True)
    if (output/"plan.json").exists() and paired.read(output/"plan.json") != plan:
        raise ValueError("恢复见证计划漂移")
    atomic_write_json(output/"plan.json",plan)
    attribution.verify_hashes(hashes)
    with exploration_lock(output):
        progress=output/"execution.json"
        used=paired.read(progress)["active_elapsed_seconds"] if progress.exists() else paired.read(
            exploration/"execution.json")["active_elapsed_seconds"]
        budget=full.EvaluationBudget(5400,used,output)
        store=ExplorationStore(output,lambda:None,budget)
        protocol=source_plan["protocol"]
        data=DatasetGenerator.load(Path(protocol["data"]))
        manifest=load_dataset_manifest(Path(protocol["data"]))
        vehicle=VehicleConfig(**manifest["vehicle_model"])
        _,models,head=collection.load_models(protocol)
        original,source,_,goal=selective.execute(172,data,manifest,vehicle,models,head,protocol,budget,replay.RecordingSource)
        expected=full.by_index(paired.read(replay.BASE/"report.json")["episodes"])[172]
        assert original.collision and original.steps == expected["steps"]
        snapshot=source.snapshots[0]
        task=reconstruct_dataset_task(data["task_meta"][172],root_seed=int(manifest["seed"]),vehicle=vehicle)
        env=task.task.scene.env
        args=dict(vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
            terminal=TerminalChecker(task.tol_pos,task.tol_yaw),env=env,replan_every=10,
            **vehicle.collision_kwargs(),collision_checker=RectangleFootprintCollisionChecker(env,
                vehicle_length=vehicle.length,vehicle_width=vehicle.width,collision_margin=0.,
                resolution=vehicle.collision_check_resolution))
        try:
            for ordinal,(v,w) in enumerate(plan["controls"]):
                def evaluate(_):
                    path=reference(snapshot,vehicle,v,w)
                    result=replay.branch(snapshot,f"primitive-{ordinal}",path,models,head,goal,vehicle,
                                         args,budget,protocol["max_steps"])
                    return dict(v=v,omega=w,**replay.summarize(result,snapshot.state,goal))
                store.execute(f"probe-{ordinal}",evaluate)
            rows=[verify_unit(output/"units"/f"probe-{i}")[0] for i in range(len(plan["controls"]))]
            attribution.verify_hashes(hashes)
            atomic_write_json(output/"report.json",dict(status="completed",rows=rows,
                successful=[r for r in rows if r["success"]],cumulative_seconds=budget.elapsed(),
                scope="only_task_172_offline_no_online_promotion"))
            print("WITNESSES",[r for r in rows if r["success"]],flush=True)
        finally: budget.save()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--exploration",type=Path,default=full.ROOT/"portfolio-selective-value-20261120")
    args=parser.parse_args()
    torch.set_num_threads(1)
    run(args.output,args.exploration)
