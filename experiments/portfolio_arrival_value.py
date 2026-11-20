"""用同状态的一次换轨后缀和最终到达训练保留/换轨收益。"""

import argparse
from collections import Counter
from hashlib import sha256 as digest
from pathlib import Path

import numpy as np
import torch

from dataset import DatasetGenerator, build_task_components
from experiments import portfolio_continuation as replay
from experiments import portfolio_continuation_ranker as ranker
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_risk_ranker as risk
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from experiments.portfolio_single_intervention import FIT, SingleInterventionSource
from interfaces import VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import ClosedLoopEngine, TerminalChecker
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


TRAIN_REPORT = full.ROOT / "portfolio-continuation-train-enriched-20261119/report.json"


class ArrivalSource(SingleInterventionSource):
    def __init__(self, *args, arrival_head, benefit_head, **kwargs):
        super().__init__(*args, continuation_head=arrival_head, trigger_head=benefit_head, **kwargs)


def choose_training_frames(tasks, trigger):
    focus = [t for t in tasks if t["collision"] or t["scene"] == "S6_loading_face"]
    rest = [t for t in tasks if t not in focus]
    rest.sort(key=lambda t: digest(("arrival-v1|" + t["task_id"]).encode()).hexdigest())
    chosen = focus + rest[:max(36 - len(focus), 0)]
    return [(t["index"], max(t["frames"], key=lambda frame: window_priority(frame, trigger))["step"])
            for t in chosen]


def window_priority(frame, trigger):
    options = frame["candidates"]
    i = next(j for j, c in enumerate(options) if c["arm"] == frame["selected"])
    labels = options[i]["hit30"] and any(not options[j]["hit30"] for j in ranker.moving_alternatives(i, options))
    score = risk.probabilities(*trigger, ranker.feature_matrix(options)[[i]])[0]
    return bool(labels), float(score), frame["step"]


def collect_suffix(index, step, data, manifest, vehicle, models, head, protocol, budget):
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
    snapshot = next(s for s in source.snapshots if s.step == step)
    paths, features = replay.candidate_features(snapshot, models, task.goal, vehicle)
    candidates = []
    for arm, path, feature, score in zip(paths, paths.values(), features, short.probabilities(*head, features), strict=True):
        budget.check()
        branch = replay.branch(snapshot, arm, path, models, head, task.goal, vehicle, args, budget,
                               protocol["max_steps"] - step)
        if arm == snapshot.arm:
            np.testing.assert_array_equal([s.to_array() for s in branch.record.states],
                                          [s.to_array() for s in original.record.states[step:]])
            assert (branch.success, branch.failure) == (original.success, original.failure)
        result = replay.summarize(branch, snapshot.state, task.goal)
        candidates.append(dict(arm=arm, features=feature.tolist(), score=float(score), **result))
    return dict(index=index, task_id=meta["task_id"], scene=meta["scene_name"],
                success=bool(original.success), frames=[dict(step=step, selected=snapshot.arm, candidates=candidates)])


def collect(output, resume):
    frozen = paired.read(replay.BASE / "plan.json")
    protocol = frozen["protocol"]
    source = paired.read(TRAIN_REPORT)
    train_plan = paired.read(TRAIN_REPORT.with_name("plan.json"))
    data, manifest = DatasetGenerator.load(replay.TRAIN), load_dataset_manifest(replay.TRAIN)
    val = {t["meta"]["task_id"] for t in paired.read(replay.BASE / "report.json")["episodes"]}
    assert source["status"] == "completed" and train_plan["scope"] == "train"
    assert all(t["task_id"] == data["task_meta"][t["index"]]["task_id"] and t["task_id"] not in val for t in source["tasks"])
    trigger_path = FIT / "trigger.pt"
    choices = choose_training_frames(source["tasks"], short.load_head(trigger_path))
    hashes = {**frozen["hashes"], **train_plan["hashes"]}
    for p in (TRAIN_REPORT, TRAIN_REPORT.with_name("plan.json"), Path(__file__), trigger_path):
        hashes[str(p.resolve())] = short.sha256(p)
    plan = dict(scope="train_arrival", choices=[list(c) for c in choices], hashes=hashes, budget=1250)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        plan_path = output / "plan.json"
        if plan_path.exists() and paired.read(plan_path) != plan:
            raise ValueError("恢复计划变化")
        assert all(short.sha256(Path(path)) == value for path, value in hashes.items())
        if not plan_path.exists():
            atomic_write_json(plan_path, plan)
        execution = output / "execution.json"
        prior = paired.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = full.EvaluationBudget(plan["budget"], prior, output)
        store = ExplorationStore(output, lambda: None, budget)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent = short.load_model_checkpoint(protocol["checkpoint"]).model
        models = {"position": parent, "reflection": short.ReflectedPredictor(parent)}
        models.update({arm: short.load_model_checkpoint(short.MODELS[arm]).model for arm in short.ARMS if arm not in models})
        predictors, head = [models[arm] for arm in short.ARMS], short.load_head(full.HEAD)
        for index, step in choices:
            row, _ = store.execute(f"task-{index}", lambda _: collect_suffix(index, step, data, manifest, vehicle,
                predictors, head, protocol, budget))
            print(index, row["scene"], row["success"], [c["arm"] for c in row["frames"][0]["candidates"] if c["success"]], flush=True)
        rows = [verify_unit(output / "units" / f"task-{i}")[0] for i, _ in choices]
        assert all(short.sha256(Path(path)) == value for path, value in hashes.items())
        atomic_write_json(output / "report.json", dict(status="completed", tasks=rows, elapsed_seconds=budget.elapsed()))
        budget.save()


def arrival_labels(tasks):
    return [{**task, "frames": [{**frame, "candidates": [{**c, "hit30": not c["success"]}
                                                       for c in frame["candidates"]]} for frame in task["frames"]]}
            for task in tasks]


def fit(data, output):
    p, source = paired.read(data.with_name("plan.json")), paired.read(data)
    tasks = source["tasks"]
    val = {t["meta"]["task_id"] for t in paired.read(replay.BASE / "report.json")["episodes"]}
    ids = {t["task_id"] for t in tasks}
    assert p["scope"] == "train_arrival" and source["status"] == "completed" and len(ids) == len(tasks) and not ids & val
    assert [t["index"] for t in tasks] == [i for i, _ in p["choices"]]
    tasks = arrival_labels(tasks)
    results, counts, error = [], Counter(), None
    for i in range(4):
        training = [task for j, task in enumerate(tasks) if j % 4 != i]
        held = tasks[i::4]
        try:
            counts_i = ranker.assess(risk.fit(ranker.samples(training)), held, ranker.fit_benefit(training))
        except ValueError as exc:
            error = str(exc)
            break
        counts.update(counts_i)
        results.append(dict(held_out=[t["task_id"] for t in held], counts=counts_i))
    qualified = error is None and counts["recovered"] >= 3 and counts["introduced"] == 0
    output.mkdir(parents=True, exist_ok=False)
    if qualified:
        for filename, (model, center, scale) in (("arrival.pt", risk.fit(ranker.samples(tasks))),
                                                ("benefit.pt", ranker.fit_benefit(tasks))):
            torch.save(dict(weights=model.state_dict(), center=center, scale=scale, data_sha256=short.sha256(data)), output / filename)
    atomic_write_json(output / "report.json", dict(status="completed", qualified=qualified, counts=counts,
        folds=results, parents=len(tasks), error=error, data_sha256=short.sha256(data)))
    print(dict(counts), "qualified", qualified, error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--from-data", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.from_data:
        fit(args.from_data, args.output)
    else:
        collect(args.output, args.resume)
