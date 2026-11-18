"""让学习到的风险估计在无干预仿真里挑选网络候选。"""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from dataset import DatasetGenerator
from experiments import reflected_prediction_study as paired
from experiments.candidate_portfolio_context import predict_global
from experiments.candidate_portfolio_study import MODELS
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationBudget, ExplorationStore, exploration_lock
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.future_reference_study import compare_episodes
from experiments.portfolio_risk_collection import ARMS
from experiments.portfolio_risk_features import occupied_in_world, preview_candidate, risk_features
from experiments.portfolio_risk_ranker import choose_candidate, probabilities
from experiments.reflected_prediction import ReflectedPredictor
from scripts.preflight_spatial_encoding import sha256
from sim import VehicleConfig
from training.checkpoint import load_model_checkpoint
from training.reporting import atomic_write_json


class LearnedPortfolioSource(paired.BudgetedSource):
    def __init__(self, pipeline, predictors, budget, mpc, head, vehicle):
        super().__init__(pipeline, predictors[0], budget)
        self.predictors = predictors
        self.mpc = mpc
        self.head = head
        self.vehicle = vehicle
        self.counts = Counter()

    def next_trajectory(self, state):
        self.budget.check()
        bev = self.sensor_pipeline.capture_bev(state.x, state.y, state.yaw)
        goal = self._goal
        parent = predict_global(self.predictors[0], bev, state, goal)
        returns = occupied_in_world(bev, state)

        def features(trajectory):
            poses = preview_candidate(self.mpc, state, trajectory)
            return risk_features(returns, poses, goal, trajectory, self.vehicle.length, self.vehicle.width)

        features_parent = features(parent)
        if probabilities(*self.head, features_parent[None])[0] < .65:
            self.counts[ARMS[0]] += 1
            return parent, 0.
        paths = [parent] + [predict_global(model, bev, state, goal) for model in self.predictors[1:]]
        vector = np.stack([features_parent] + [features(path) for path in paths[1:]])
        chosen = choose_candidate(vector, probabilities(*self.head, vector))
        self.counts[ARMS[chosen]] += 1
        return paths[chosen], 0.


def load_head(path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    center, scale = state["center"], state["scale"]
    net = nn.Sequential(nn.Linear(len(center), 24), nn.Tanh(), nn.Linear(24, 1))
    net.load_state_dict(state["weights"])
    return net.eval(), center, scale


def run(output, risk, training_data, seed, seconds, resume):
    if not 0 < seconds <= 900:
        raise ValueError("本次47任务最多900秒活动预算")
    model_file = risk / "ranker.pt"
    rank_report = paired.read(risk / "report.json")
    if (not rank_report["screening_passed"] or tuple(rank_report["arm_order"]) != ARMS
            or rank_report["data_sha256"] != sha256(training_data)):
        raise ValueError("风险评分未过隔离验证，或训练数据身份不一致")
    protocol_path = paired.BASES[seed]
    archive = paired.read(protocol_path)
    protocol = archive["evaluation"]
    data_path = Path(protocol["data"])
    indices = paired.read(paired.PANEL)["evaluation"]["selected_indices"]
    expected = {row["meta"]["dataset_index"]: row for row in archive["episodes"]}
    training_ids = {task["task_id"] for task in paired.read(training_data)["tasks"]}
    if training_ids & {expected[i]["meta"]["task_id"] for i in indices}:
        raise ValueError("闭环任务与风险训练任务重叠")
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        placement = output / "execution.json"
        used = paired.read(placement)["active_elapsed_seconds"] if placement.exists() else 0.
        budget = ExplorationBudget(seconds, used=used, progress_path=placement)
        plan_path = output / "plan.json"
        files = [Path(__file__), Path(paired.__file__), model_file, risk / "report.json", training_data,
                 protocol_path, paired.PANEL, data_path, *[MODELS[a] for a in ARMS if a != "reflection"],
                 *(Path("experiments") / f"{name}.py" for name in (
                     "portfolio_risk_features", "portfolio_risk_ranker", "candidate_portfolio_context",
                     "reflected_prediction", "future_reference_mpc", "exploration_store")),
                 Path("controller/mpc.py"), Path("runtime/engine.py")]
        hashes = {str(path): sha256(path) for path in files}
        plan = dict(hashes=hashes, indices=indices, seed=seed, seconds=seconds, arm_order=list(ARMS))
        if plan_path.exists():
            if paired.read(plan_path) != plan:
                raise ValueError("选轨闭环恢复身份不一致")
        else:
            atomic_write_json(plan_path, plan)
        identities = {p: (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in hashes}

        def check_identity():
            for path, (size, mtime) in identities.items():
                stat = Path(path).stat()
                if (stat.st_size, stat.st_mtime_ns) != (size, mtime):
                    raise ValueError(f"执行过程中源变化：{path}")

        store = ExplorationStore(output, check_identity, budget)
        data = DatasetGenerator.load(data_path)
        manifest = load_dataset_manifest(data_path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent = load_model_checkpoint(protocol["checkpoint"])
        models = {"position": parent.model, "reflection": ReflectedPredictor(parent.model)}
        models.update({name: load_model_checkpoint(MODELS[name]).model
                       for name in ARMS if name not in models})
        predictors = [models[name] for name in ARMS]
        head = load_head(model_file)

        def evaluate(index):
            controller = None
            source = None

            def build_controller(**kwargs):
                nonlocal controller
                controller = FutureReferenceMPC(**kwargs)
                return controller

            def build_source(pipeline, model, budget):
                nonlocal source
                source = LearnedPortfolioSource(pipeline, predictors, budget, controller, head, vehicle)
                return source

            with patch.object(paired, "FutureReferenceMPC", build_controller), patch.object(
                    paired, "BudgetedSource", build_source):
                row = paired.evaluate_case(index, data, manifest, vehicle, parent.model, protocol,
                                           expected[index], budget)
            row["portfolio_counts"] = dict(source.counts)
            return row

        rows = []
        try:
            for index in indices:
                row, _ = store.execute(f"task-{index}", lambda _: evaluate(index))
                rows.append(row)
                print(index, row["success"], row["failure"], row["portfolio_counts"], flush=True)
                atomic_write_json(output / "progress.json", dict(completed=len(rows), count=len(indices)))
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", error=str(exc), episodes=rows))
            raise
        summary = compare_episodes([expected[i] for i in indices], rows, indices)
        outcome = dict(status="completed", seed=seed, episodes=rows, comparison=summary,
                       threshold_passed=paired.quality_gate(summary), elapsed_seconds=budget.elapsed())
        atomic_write_json(output / "report.json", outcome)
        print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--risk", type=Path, required=True)
    parser.add_argument("--training-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=paired.BASES, default=0)
    parser.add_argument("--seconds", type=float, default=650)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.risk, args.training_data, args.seed, args.seconds, args.resume)
