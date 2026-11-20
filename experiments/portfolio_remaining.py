"""独立复核学习选轨未解碰撞，并运行有界阈值对照。"""

import argparse
from collections import Counter, deque
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock
from experiments.future_reference_study import compare_episodes
from planner import RectangleFootprintCollisionChecker
from sim import VehicleConfig
from training.reporting import atomic_write_json


OLD = full.ROOT / "portfolio-selection-full-20261118/report.json"
SAFETY_CONTROLS = (11, 55, 121, 132, 137, 142, 146, 173, 186, 188, 190, 191, 192, 206,
                   211, 223, 258, 264, 272, 277, 290, 291, 294, 297, 298)


def select(features, scores, trigger, gap):
    if scores[0] < trigger:
        return 0
    minimum_movement = max(.08, .3 * features[0, 9])
    eligible = [i for i in range(1, len(scores))
                if scores[i] <= scores[0] - gap and features[i, 9] >= minimum_movement]
    return min(eligible, key=lambda i: (scores[i], -features[i, 8])) if eligible else 0


class ObservedSource(full.TimedPortfolioSource):
    def __init__(self, *args, trigger, gap, capture):
        super().__init__(*args)
        self.trigger, self.gap, self.capture = trigger, gap, capture
        self.last = deque(maxlen=3)
        self.first_switch = None
        self.decisions = []

    def _options(self, bev, state, mpc, parent, parent_features, returns):
        paths = [parent] + [short.predict_global(model, bev, state, self._goal)
                            for model in self.predictors[1:]]
        poses = [short.preview_candidate(mpc, state, path) for path in paths]
        features = [parent_features] + [self._features(returns, poses[i], path)
                                        for i, path in enumerate(paths[1:], start=1)]
        return paths, poses, np.stack(features)

    def _features(self, returns, poses, path):
        return short.risk_features(returns, poses, self._goal, path, self.vehicle.length,
                                   self.vehicle.width)

    def next_trajectory(self, state):
        import time

        self.budget.check()
        before = time.perf_counter_ns()
        bev = self.sensor_pipeline.capture_bev(state.x, state.y, state.yaw)
        parent = short.predict_global(self.predictors[0], bev, state, self._goal)
        returns = short.occupied_in_world(bev, state)
        poses = short.preview_candidate(self.mpc, state, parent)
        primary = self._features(returns, poses, parent)
        parent_score = float(short.probabilities(*self.head, primary[None])[0])
        chosen, paths = 0, [parent]
        if parent_score >= self.trigger:
            paths, _, features = self._options(bev, state, self.mpc, parent, primary, returns)
            scores = short.probabilities(*self.head, features)
            chosen = select(features, scores, self.trigger, self.gap)
        if self.capture:
            entry = (len(self.decisions) * 10, deepcopy(state), deepcopy(self.mpc),
                     bev, parent, primary, returns, chosen)
            self.last.append(entry)
            if chosen and self.first_switch is None:
                self.first_switch = entry
            self.decisions.append(dict(parent_score=parent_score, selected=short.ARMS[chosen],
                                       alternatives_evaluated=len(paths) > 1))
        self.counts[short.ARMS[chosen]] += 1
        elapsed = (time.perf_counter_ns() - before) / 1e6
        self.call_ms.append(elapsed)
        return paths[chosen], elapsed

    def audit(self, checker):
        entries = {e[0]: e for e in self.last}
        if self.first_switch is not None:
            entries[self.first_switch[0]] = self.first_switch
        result = []
        for step, state, mpc, bev, parent, primary, returns, chosen in sorted(entries.values()):
            _, poses, features = self._options(bev, state, mpc, parent, primary, returns)
            scores = short.probabilities(*self.head, features)
            truth = [next((i for i, (a, b) in enumerate(zip(path[:-1], path[1:]))
                           if not checker.swept_segment_free(a, b)), None) for path in poses]
            result.append(dict(step=step, selected=chosen, scores=scores.tolist(),
                               features=features.tolist(), hit_steps=truth))
        return result


def run(output, mode, trigger, gap, resume, seed):
    protocol, aligned, short_replays, hashes = full.checked_inputs()
    if seed != 0:
        protocol = {**protocol, "control_seed": seed}
    old = full.by_index(paired.read(OLD)["episodes"])
    collisions = [i for i, row in old.items() if row["collision"]]
    if mode == "diagnosis":
        if seed != 0 or (trigger, gap) != (.65, .35):
            raise ValueError("诊断须与正式基线同策略")
        indices = sorted(set(collisions + list(SAFETY_CONTROLS)))
    elif mode == "screen":
        indices = sorted(set(collisions + list(SAFETY_CONTROLS)))
    elif mode == "full":
        indices = list(range(300))
    else:
        indices = paired.read(paired.PANEL)["evaluation"]["selected_indices"]
    budget_limit = 2200 if mode == "full" else 640
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        plan_path = output / "plan.json"
        hashes.update({str(path.resolve()): short.sha256(path) for path in (OLD, Path(__file__))})
        plan = dict(hashes=hashes, indices=indices, seed=seed, protocol=protocol, mode=mode,
                    trigger=trigger, gap=gap, budget_seconds=budget_limit)
        if plan_path.exists():
            if paired.read(plan_path) != plan:
                raise ValueError("恢复计划不一致")
        else:
            atomic_write_json(plan_path, plan)
        identity = {path: (Path(path).stat().st_mtime_ns, Path(path).stat().st_size) for path in hashes}

        def verify():
            for path, (mtime, size) in identity.items():
                stat = Path(path).stat()
                if (stat.st_mtime_ns, stat.st_size) != (mtime, size):
                    raise ValueError(f"冻结输入已改写：{path}")

        execution = output / "execution.json"
        used = paired.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = full.EvaluationBudget(budget_limit, used, output)
        store = ExplorationStore(output, verify, budget)
        data_path = Path(protocol["data"])
        data, manifest = DatasetGenerator.load(data_path), load_dataset_manifest(data_path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent = short.load_model_checkpoint(protocol["checkpoint"])
        models = {"position": parent.model, "reflection": short.ReflectedPredictor(parent.model)}
        models.update({name: short.load_model_checkpoint(short.MODELS[name]).model
                       for name in short.ARMS if name not in models})
        predictors, head = [models[name] for name in short.ARMS], short.load_head(full.HEAD)

        def evaluate(index):
            source = controller = checker = None

            def build_controller(**kwargs):
                nonlocal controller
                controller = short.FutureReferenceMPC(**kwargs)
                return controller

            def build_source(pipeline, _model, budget):
                nonlocal source
                source = ObservedSource(pipeline, predictors, budget, controller, head, vehicle,
                                        trigger=trigger, gap=gap, capture=mode == "diagnosis")
                return source

            def build_checker(*args, **kwargs):
                nonlocal checker
                checker = RectangleFootprintCollisionChecker(*args, **kwargs)
                return checker

            with patch.object(paired, "FutureReferenceMPC", build_controller), patch.object(
                    paired, "BudgetedSource", build_source), patch.object(
                    paired, "RectangleFootprintCollisionChecker", build_checker):
                row = paired.evaluate_case(index, data, manifest, vehicle, parent.model, protocol,
                                           aligned[index], budget)
            row.update(portfolio_counts=dict(source.counts), selection_ms=source.call_ms)
            if mode == "diagnosis":
                if any(row[k] != old[index][k] for k in full.OUTCOME_KEYS):
                    raise ValueError(f"诊断未精确复现：{index}")
                row.update(observed=source.audit(checker), decisions=source.decisions)
            return row

        rows = []
        try:
            for index in indices:
                row, _ = store.execute(f"task-{index}", lambda _: evaluate(index))
                rows.append(row)
                atomic_write_json(output / "progress.json", dict(
                    completed=len(rows), count=len(indices), success=sum(r["success"] for r in rows),
                    collision=sum(r["collision"] for r in rows), last_index=index))
                print(index, row["failure"] or "success", flush=True)
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", error=str(exc), episodes=rows))
            budget.save()
            raise
        outcome = full.outcome_report(old, rows, indices)
        outcome.update(status="completed", protocol=protocol, episodes=rows, elapsed_seconds=budget.elapsed())
        atomic_write_json(output / "report.json", outcome)
        print(outcome["comparison"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=["diagnosis", "screen", "full", "repeat"], required=True)
    parser.add_argument("--trigger", type=float, default=.65)
    parser.add_argument("--gap", type=float, default=.35)
    parser.add_argument("--seed", type=int, choices=[0, 1], default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.mode, args.trigger, args.gap, args.resume, args.seed)
