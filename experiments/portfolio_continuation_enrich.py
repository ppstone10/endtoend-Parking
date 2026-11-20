"""复用历史困难训练任务，扩大三轮价值训练样本。"""

import argparse
from pathlib import Path

import torch

from dataset import DatasetGenerator
from experiments import portfolio_continuation as replay
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


def run(initial, output, resume):
    historical = full.TRAIN
    first = paired.read(initial)
    first_plan = paired.read(initial.with_name("plan.json"))
    additions = paired.read(historical)["tasks"]
    from_baseline = paired.read(replay.BASE / "plan.json")
    protocol = from_baseline["protocol"]
    data = DatasetGenerator.load(replay.TRAIN)
    manifest = load_dataset_manifest(replay.TRAIN)
    validation = {t["meta"]["task_id"] for t in paired.read(replay.BASE / "report.json")["episodes"]}
    old_ids = {r["task_id"] for r in first["tasks"]}
    if first_plan["scope"] != "train" or first["status"] != "completed":
        raise ValueError("需要完整训练域首轮")
    indices = [r["index"] for r in additions if r["task_id"] not in old_ids]
    assert all(data["task_meta"][r["index"]]["task_id"] == r["task_id"] for r in additions)
    assert not (validation & (old_ids | {data["task_meta"][i]["task_id"] for i in indices}))
    hashes = dict(first_plan["hashes"])
    for path in (initial, initial.with_name("plan.json"), historical, Path(__file__)):
        hashes[str(path.resolve())] = short.sha256(path)
    plan = dict(scope="train", indices=first_plan["indices"] + indices, extra=indices, hashes=hashes)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        plan_path = output / "plan.json"
        if plan_path.exists() and paired.read(plan_path) != plan:
            raise ValueError("扩充计划变化")
        assert all(short.sha256(Path(path)) == value for path, value in hashes.items())
        if not plan_path.exists():
            atomic_write_json(plan_path, plan)
        execution = output / "execution.json"
        used = paired.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = full.EvaluationBudget(850, used, output)
        store = ExplorationStore(output, lambda: None, budget)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent = short.load_model_checkpoint(protocol["checkpoint"]).model
        models = {"position": parent, "reflection": short.ReflectedPredictor(parent)}
        models.update({name: short.load_model_checkpoint(short.MODELS[name]).model for name in short.ARMS if name not in models})
        predictors, head = [models[name] for name in short.ARMS], short.load_head(full.HEAD)
        for i in indices:
            row, _ = store.execute(f"task-{i}", lambda _: replay.replay_task(i, data, manifest, vehicle,
                predictors, head, protocol, None, budget))
            print(i, row["collision"], flush=True)
        assert all(short.sha256(Path(path)) == value for path, value in hashes.items())
        rows = [verify_unit(output / "units" / f"task-{i}")[0] for i in indices]
        atomic_write_json(output / "report.json", dict(status="completed", tasks=first["tasks"] + rows,
                                                        elapsed_seconds=budget.elapsed()))
        budget.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.initial, args.output, args.resume)
