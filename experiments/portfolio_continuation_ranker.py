"""独立训练父任务上的三轮风险评分验证。"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments import portfolio_risk_ranker as risk
from experiments import reflected_prediction_study as paired
from experiments.portfolio_continuation import BASE
from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


def feature_matrix(candidates):
    return np.asarray([[*c["features"], c["score"]] for c in candidates], dtype=np.float32)


def moving_alternatives(selected, candidates):
    minimum = max(.08, .3 * candidates[selected]["features"][9])
    return [i for i, item in enumerate(candidates) if i != selected and item["features"][9] >= minimum]


def choose(selected, candidates, predictions):
    if predictions[selected] < .65:
        return selected
    eligible = [i for i in moving_alternatives(selected, candidates) if predictions[i] <= predictions[selected] - .35]
    return min(eligible, key=lambda i: (predictions[i], -candidates[i]["features"][8])) if eligible else selected


def choose_with_benefit(selected, candidates, predictions, benefit):
    if benefit < .65:
        return selected
    eligible = moving_alternatives(selected, candidates)
    best = min(eligible, key=lambda i: predictions[i], default=selected)
    return best if predictions[best] < predictions[selected] else selected


def samples(tasks):
    return [{"rows": [{"candidates": [dict(features=f.tolist(), hit_step=0 if c["hit30"] else None)
                                      for f, c in zip(feature_matrix(frame["candidates"]), frame["candidates"], strict=True)]}
                      for frame in task["frames"]]} for task in tasks]


def fit_benefit(tasks):
    labels = []
    for task in tasks:
        frames = []
        for frame in task["frames"]:
            options = frame["candidates"]
            selected = next(i for i, c in enumerate(options) if c["arm"] == frame["selected"])
            gain = options[selected]["hit30"] and any(not options[i]["hit30"]
                                                       for i in moving_alternatives(selected, options))
            frames.append(dict(candidates=[dict(features=feature_matrix(options)[selected].tolist(),
                                               hit_step=0 if gain else None)]))
        labels.append(dict(rows=frames))
    return risk.fit(labels)


def assess(head, tasks, trigger=None):
    count = Counter()
    for task in tasks:
        for frame in task["frames"]:
            options = frame["candidates"]
            selected = next(i for i, c in enumerate(options) if c["arm"] == frame["selected"])
            old = options[selected]
            features = feature_matrix(options)
            scores = risk.probabilities(*head, features)
            decision = options[choose(selected, options, scores) if trigger is None else choose_with_benefit(
                selected, options, scores, risk.probabilities(*trigger, features[[selected]])[0])]
            count.update(frames=1, original_hits=int(old["hit30"]), predicted_hits=int(decision["hit30"]),
                         recovered=int(old["hit30"] and not decision["hit30"]),
                         introduced=int(not old["hit30"] and decision["hit30"]),
                         changed=int(old is not decision), delayed_original_hits=int(old["hit30"] and not old["hit10"]))
    return count


def run(data, output, benefit_trigger=False):
    source = paired.read(data)
    plan = paired.read(data.with_name("plan.json"))
    tasks = source["tasks"]
    train_ids = {r["task_id"] for r in tasks}
    validation_ids = {r["meta"]["task_id"] for r in paired.read(BASE / "report.json")["episodes"]}
    if (source["status"] != "completed" or plan["scope"] != "train" or len(train_ids) != len(tasks)
            or len(tasks) < 8 or train_ids & validation_ids
            or [r["index"] for r in tasks] != plan["indices"]):
        raise ValueError("需要完整且独立的训练父任务")
    folds = [tasks[i::4] for i in range(4)]
    counts, reports = Counter(), []
    for held_id, held in enumerate(folds):
        train = [t for i, group in enumerate(folds) if i != held_id for t in group]
        report = assess(risk.fit(samples(train)), held, fit_benefit(train) if benefit_trigger else None)
        counts.update(report)
        reports.append(dict(heldout_ids=[t["task_id"] for t in held], counts=report))
    qualified = counts["recovered"] >= 3 and counts["introduced"] <= counts["recovered"] // 3
    output.mkdir(parents=True, exist_ok=False)
    if qualified:
        model, center, scale = risk.fit(samples(tasks))
        torch.save(dict(weights=model.state_dict(), center=center, scale=scale,
                        data_sha256=sha256(data)), output / "ranker.pt")
        if benefit_trigger:
            model, center, scale = fit_benefit(tasks)
            torch.save(dict(weights=model.state_dict(), center=center, scale=scale,
                            data_sha256=sha256(data)), output / "trigger.pt")
    atomic_write_json(output / "report.json", dict(status="completed", counts=counts, folds=reports,
        qualified=qualified, parent_count=len(tasks), data_sha256=sha256(data), benefit_trigger=benefit_trigger))
    print(dict(counts), "qualified", qualified, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--benefit-trigger", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.output, args.benefit_trigger)
