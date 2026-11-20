"""对末段未找到成功见证的#184补查三个较早时点，不训练或修改策略。"""

import argparse
from pathlib import Path

import torch

from dataset import DatasetGenerator
from experiments import portfolio_continuation as replay
from experiments import portfolio_failure_attribution as attribution
from experiments import portfolio_preference_data as preference_data
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


def run(output, attribution_root):
    source_plan, baseline = attribution.prepare(attribution_root)
    hashes = dict(source_plan["hashes"])
    for path in (Path(__file__), attribution_root / "plan.json"):
        hashes[str(path.resolve())] = short.sha256(path)
    plan = dict(index=184, checkpoints=[0, 130, 200], hashes=hashes,
                protocol=source_plan["protocol"], budget_seconds=600,
                scope="较早采样时点；首次替换后恢复冻结选轨，不是持续锁定候选")
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / "plan.json"
    if plan_path.exists() and paired.read(plan_path) != plan:
        raise ValueError("禁止覆盖不同的早期分支计划")
    if not plan_path.exists():
        atomic_write_json(plan_path, plan)
    with exploration_lock(output):
        attribution.verify_hashes(hashes)
        progress = output / "execution.json"
        used = paired.read(progress)["active_elapsed_seconds"] if progress.exists() else 0.
        budget = full.EvaluationBudget(600, used, output)
        store = ExplorationStore(output, lambda: None, budget)
        protocol = plan["protocol"]
        path = Path(protocol["data"])
        data, manifest = DatasetGenerator.load(path), load_dataset_manifest(path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        _, models, head = preference_data.load_models(protocol)
        try:
            store.execute("task-184", lambda _: replay.replay_task(184, data, manifest, vehicle,
                models, head, protocol, set(plan["checkpoints"]), budget, baseline[184]))
        finally:
            budget.save()
        task, _ = verify_unit(output / "units/task-184")
        attribution.verify_hashes(hashes)
        atomic_write_json(output / "report.json", dict(status="completed", task=task,
            summary=attribution.describe_branches(task), elapsed_seconds=budget.elapsed(),
            limits="复用相同观测、求解器和传感器状态；原候选分支精确匹配；不代表全时点穷举"))
        print(dict(status="completed", **attribution.describe_branches(task)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--attribution", type=Path,
                        default=full.ROOT / "portfolio-failure-attribution-20261119")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.attribution)
