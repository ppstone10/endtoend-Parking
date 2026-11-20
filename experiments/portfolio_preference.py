"""用完整后缀的保留/换轨胜负训练配对评分并独立筛查闭环。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from dataset import DatasetGenerator
from experiments import portfolio_continuation as replay
from experiments import portfolio_continuation_ranker as ranker
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_preference_data as collection
from experiments import portfolio_risk_ranker as risk
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import portfolio_single_intervention as single
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


HARM, TIE, GAIN = range(3)
GAIN_MIN, HARM_MAX = .55, .15
SCREEN_LIMIT = 1350


class PreferenceHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(width, 24), nn.Tanh(), nn.Linear(24, 2))

    def forward(self, reference, alternative):
        left, right = self.score(reference), self.score(alternative)
        difference = right[..., 0] - left[..., 0]
        tie = (left[..., 1] + right[..., 1]) * .5
        return torch.stack((-difference, tie, difference), dim=-1)


def pair_label(reference, alternative):
    return TIE + int(alternative["success"]) - int(reference["success"])


def features(candidates):
    return np.array([[*c["features"], *c["goal_features"], c["score"]] for c in candidates], dtype=np.float32)


def fit_preference(tasks):
    left, right, labels = [], [], []
    for task in tasks:
        for frame in task["frames"]:
            options = frame["candidates"]
            assert options[0]["arm"] == frame["selected"]
            values = features(options)
            for j in ranker.moving_alternatives(0, options):
                left.append(values[0])
                right.append(values[j])
                labels.append(pair_label(options[0], options[j]))
    if set(labels) != {HARM, TIE, GAIN}:
        raise ValueError("训练折需要同时含改善、持平和变差三类")
    left = torch.from_numpy(np.stack(left))
    right = torch.from_numpy(np.stack(right))
    labels = torch.tensor(labels, dtype=torch.long)
    combined = torch.cat((left, right))
    center, scale = combined.mean(0), combined.std(0, unbiased=False).clamp_min(1e-3)
    left, right = (left - center) / scale, (right - center) / scale
    torch.manual_seed(20261119)
    head = PreferenceHead(len(center))
    optimizer = torch.optim.Adam(head.parameters(), lr=.005, weight_decay=.01)
    for _ in range(220):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(head(left, right), labels)
        if not bool(torch.isfinite(loss)):
            raise ValueError("配对评分损失非有限")
        loss.backward()
        optimizer.step()
    return head.eval(), center, scale


@torch.no_grad()
def preference_decision(head, options):
    eligible = ranker.moving_alternatives(0, options)
    if not eligible:
        return 0, 0
    model, center, scale = head
    x = (torch.from_numpy(features(options)) - center) / scale
    probabilities = model(x[0], x[eligible]).softmax(dim=-1).numpy()
    best = max(range(len(eligible)), key=lambda i: (probabilities[i, GAIN], -probabilities[i, HARM]))
    top = eligible[best]
    switch = probabilities[best, GAIN] >= GAIN_MIN and probabilities[best, HARM] <= HARM_MAX
    return top, top if switch else 0


def absolute_control(tasks):
    labelled = [{**task, "frames": [{**frame, "candidates": [
        {**c, "features": c["features"] + c["goal_features"], "hit30": not c["success"]}
        for c in frame["candidates"]]} for frame in task["frames"]]} for task in tasks]
    value = risk.fit(ranker.samples(labelled))
    gate = ranker.fit_benefit(labelled)

    def decide(options):
        x = features(options)
        probabilities = risk.probabilities(*value, x)
        moving = ranker.moving_alternatives(0, options)
        top = min(moving, key=lambda j: probabilities[j], default=0)
        chance = risk.probabilities(*gate, x[[0]])[0]
        return top, ranker.choose_with_benefit(0, options, probabilities, chance)

    return decide


def folds_for(tasks):
    """一个父任务的全部时点进入同一折，尽量分散场景和结果。"""
    groups = defaultdict(list)
    for task in tasks:
        groups[task["scene"], task["success"]].append(task)
    folds = [[] for _ in range(4)]
    for offset, tasks in enumerate(groups.values()):
        for i, task in enumerate(tasks):
            folds[(i + offset) % len(folds)].append(task)
    return folds


def assess(tasks, decide):
    rows = []
    for task in tasks:
        original = task["success"]
        recoverable = top_arrival = False
        first = None
        for frame in sorted(task["frames"], key=lambda frame: frame["step"]):
            options = frame["candidates"]
            assert options[0]["arm"] == frame["selected"] and options[0]["success"] == original
            eligible = ranker.moving_alternatives(0, options)
            top, chosen = decide(options)
            recoverable |= not original and any(options[j]["success"] for j in eligible)
            top_arrival |= not original and top != 0 and options[top]["success"]
            if chosen and first is None:
                first = dict(step=frame["step"], arm=options[chosen]["arm"],
                             success=options[chosen]["success"], failure=options[chosen]["failure"])
        rows.append(dict(index=task["index"], task_id=task["task_id"], scene=task["scene"],
                         original=original, recoverable=recoverable, top_arrival=top_arrival, first=first,
                         success=original if first is None else first["success"]))
    return rows


def summary(rows):
    return dict(parents=len(rows), original_success=sum(r["original"] for r in rows),
                recoverable=sum(r["recoverable"] for r in rows), top_arrival=sum(r["top_arrival"] for r in rows),
                switched=sum(r["first"] is not None for r in rows),
                first_recovered=sum(not r["original"] and r["success"] for r in rows),
                first_lost=sum(r["original"] and not r["success"] for r in rows))


def fit(data, output):
    plan = paired.read(data.with_name("plan.json"))
    report = paired.read(data)
    tasks = report["tasks"]
    validation = {r["meta"]["task_id"] for r in paired.read(replay.BASE / "report.json")["episodes"]}
    ids = {t["task_id"] for t in tasks}
    assert plan["scope"] == "train_preference" and report["status"] == "completed"
    assert [t["index"] for t in tasks] == plan["indices"] and len(ids) == len(tasks) and not ids & validation
    assert all(verify_unit(data.parent / "units" / f"task-{t['index']}")[0] == t for t in tasks)
    assert all(short.sha256(Path(path)) == value for path, value in plan["hashes"].items())
    parts = folds_for(tasks)
    results = {"absolute": [], "preference": []}
    for i, held in enumerate(parts):
        training = [task for j, group in enumerate(parts) if j != i for task in group]
        assert held and not {t["task_id"] for t in training} & {t["task_id"] for t in held}
        absolute = absolute_control(training)
        head = fit_preference(training)
        for name, decide in (("absolute", absolute), ("preference", lambda options: preference_decision(head, options))):
            results[name].extend(dict(row, fold=i) for row in assess(held, decide))
    metrics = {name: summary(rows) for name, rows in results.items()}
    old, new = metrics["absolute"], metrics["preference"]
    qualified = (new["top_arrival"] > old["top_arrival"] and new["first_recovered"] >= 3
                 and new["first_lost"] <= min(1, old["first_lost"]))
    output.mkdir(parents=True, exist_ok=False)
    digest = short.sha256(data)
    if qualified:
        head, center, scale = fit_preference(tasks)
        torch.save(dict(weights=head.state_dict(), center=center, scale=scale, data_sha256=digest),
                   output / "preference.pt")
    atomic_write_json(output / "report.json", dict(status="completed", qualified=qualified, metrics=metrics,
        policies=results, data_sha256=digest, data_path=str(data.resolve()),
        gain_min=GAIN_MIN, harm_max=HARM_MAX, source_sha256=short.sha256(Path(__file__))))
    print(metrics, "qualified", qualified, flush=True)


class PreferenceSource(handoff.NominalPreviewSource):
    def __init__(self, *args, preference, **kwargs):
        super().__init__(*args, **kwargs)
        self.preference = preference

    def begin(self, start, goal):
        self.intervention_step = None
        super().begin(start, goal)

    def next_trajectory(self, state):
        if self.intervention_step is not None:
            return super().next_trajectory(state)
        started = time.perf_counter_ns()
        capture = self.sensor_pipeline.capture_bev
        observed = []
        counts = self.counts.copy()
        previous_allowed = self.mpc._progress_traj is not None and not self.used_previous

        def observe(*args):
            observed.append(capture(*args))
            return observed[-1]

        with patch.object(self.sensor_pipeline, "capture_bev", new=observe):
            selected, _ = super().next_trajectory(state)
        arm, = self.counts - counts
        bev, = observed
        snapshot = replay.Snapshot(self.mpc.search_counts["solves"], state, self.mpc,
                                   self.sensor_pipeline, bev, arm, selected, previous_allowed)
        paths, options = collection.candidate_options(snapshot, self.predictors, self.head, self._goal, self.vehicle)
        _, chosen = preference_decision(self.preference, options)
        if chosen:
            alternative = options[chosen]["arm"]
            self.counts[arm] -= 1
            if not self.counts[arm]:
                del self.counts[arm]
            self.counts[alternative] += 1
            self.used_previous = alternative == "previous"
            self.intervention_step = snapshot.step
            selected = paths[alternative]
        self.call_ms[-1] = (time.perf_counter_ns() - started) / 1e6
        return selected, self.call_ms[-1]


def screen(fitted, output, resume):
    fit_report = paired.read(fitted / "report.json")
    if (not fit_report["qualified"] or fit_report["source_sha256"] != short.sha256(Path(__file__))
            or fit_report["data_sha256"] != short.sha256(Path(fit_report["data_path"]))):
        raise ValueError("配对评分未通过父任务验证，或冻结身份变化")
    weights = torch.load(fitted / "preference.pt", weights_only=True, map_location="cpu")
    assert weights["data_sha256"] == fit_report["data_sha256"]
    model = PreferenceHead(len(weights["center"]))
    model.load_state_dict(weights["weights"])
    frozen = paired.read(single.TRIAL / "plan.json")
    protocol = frozen["protocol"]
    baseline, indices = single.panel()
    hashes = dict(frozen["hashes"])
    for path in (Path(__file__), Path(collection.__file__), Path(single.__file__), replay.BASE / "report.json",
                 single.TRIAL / "report.json", fitted / "report.json", fitted / "preference.pt", Path(fit_report["data_path"])):
        hashes[str(path.resolve())] = short.sha256(path)
    plan = dict(indices=indices, protocol=protocol, hashes=hashes, budget=SCREEN_LIMIT)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        path = output / "plan.json"
        if path.exists() and paired.read(path) != plan:
            raise ValueError("闭环恢复计划变化")
        assert all(short.sha256(Path(item)) == value for item, value in hashes.items())
        if not path.exists():
            atomic_write_json(path, plan)
        execution = output / "execution.json"
        used = paired.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = full.EvaluationBudget(SCREEN_LIMIT, used, output)
        store = ExplorationStore(output, lambda: None, budget)
        path = Path(protocol["data"])
        data, manifest = DatasetGenerator.load(path), load_dataset_manifest(path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent, models, head = collection.load_models(protocol)

        def evaluate(index):
            mpc = source = None

            def controller(**kwargs):
                nonlocal mpc
                mpc = handoff.NominalPreviewMPC(**kwargs)
                return mpc

            def planner(pipeline, _model, current_budget):
                nonlocal source
                source = PreferenceSource(pipeline, models, current_budget, mpc, head, vehicle,
                    trigger=.65, gap=.35, capture=False, preference=(model.eval(), weights["center"], weights["scale"]))
                return source

            with patch.multiple(paired, FutureReferenceMPC=controller, BudgetedSource=planner):
                row = paired.evaluate_case(index, data, manifest, vehicle, parent, protocol, baseline[index], budget)
            row.update(portfolio_counts=dict(source.counts), selection_ms=source.call_ms,
                       intervention_step=source.intervention_step)
            if source.intervention_step is None:
                assert all(row[key] == baseline[index][key] for key in full.OUTCOME_KEYS)
            return row

        for index in indices:
            store.execute(f"task-{index}", lambda _: evaluate(index))
        rows = [verify_unit(output / "units" / f"task-{i}")[0] for i in indices]
        assert all(short.sha256(Path(item)) == value for item, value in hashes.items())
        result = full.outcome_report(baseline, rows, indices)
        atomic_write_json(output / "report.json", dict(status="completed", episodes=rows,
                                                       elapsed_seconds=budget.elapsed(), **result))
        budget.save()
        print(result["comparison"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    trainer = commands.add_parser("fit")
    trainer.add_argument("data", type=Path)
    trainer.add_argument("output", type=Path)
    runner = commands.add_parser("screen")
    runner.add_argument("fitted", type=Path)
    runner.add_argument("output", type=Path)
    runner.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "fit":
        fit(args.data, args.output)
    else:
        screen(args.fitted, args.output, args.resume)
