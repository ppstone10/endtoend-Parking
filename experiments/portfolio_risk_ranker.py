"""仅用训练域扫掠标签拟合小型候选风险网络。"""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


def choose_candidate(features, risk):
    """保守切换，要求明显风险差和可见的运动。"""
    if risk[0] < .65:
        return 0
    alternatives = [i for i in range(1, len(risk))
                    if risk[i] <= risk[0] - .35 and features[i, 9] >= max(.08, .3 * features[0, 9])]
    return min(alternatives, key=lambda i: (risk[i], -features[i, 8])) if alternatives else 0


def flatten(tasks):
    return [row["candidates"] for task in tasks for row in task["rows"]]


def samples(tasks):
    rows = [item for frame in flatten(tasks) for item in frame]
    x = torch.tensor([row["features"] for row in rows], dtype=torch.float32)
    y = torch.tensor([row["hit_step"] is not None for row in rows], dtype=torch.float32)
    return x, y


def fit(tasks):
    x, y = samples(tasks)
    positives = y.sum()
    if not 0 < positives < len(y):
        raise ValueError("风险拟合需要足够的正负窗口")
    center, scale = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-3)
    x = (x - center) / scale
    torch.manual_seed(20261118)
    net = nn.Sequential(nn.Linear(x.shape[1], 24), nn.Tanh(), nn.Linear(24, 1))
    optimizer = torch.optim.Adam(net.parameters(), lr=.005, weight_decay=.01)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(y) - positives) / positives)
    for _ in range(200):
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(net(x).squeeze(-1), y)
        if not bool(torch.isfinite(loss)):
            raise ValueError("风险拟合非有限")
        loss.backward()
        optimizer.step()
    return net.eval(), center, scale


@torch.no_grad()
def probabilities(net, center, scale, features):
    return net((torch.as_tensor(features, dtype=center.dtype) - center) / scale).sigmoid().squeeze(-1).numpy()


def evaluate(head, tasks):
    counts = Counter()
    for options in flatten(tasks):
        features = np.asarray([row["features"] for row in options], dtype=np.float32)
        risk = probabilities(*head, features)
        selection = choose_candidate(features, risk)
        parent_hit = options[0]["hit_step"] is not None
        selected_hit = options[selection]["hit_step"] is not None
        counts.update(frame=1, parent_hit=int(parent_hit), switched=int(selection != 0),
                      selected_hit=int(selected_hit), recovered=int(parent_hit and not selected_hit),
                      introduced=int(not parent_hit and selected_hit))
        counts["oracle_recoverable"] += int(parent_hit and any(
            row["hit_step"] is None and features[i, 9] >= max(.08, .3 * features[0, 9])
            for i, row in enumerate(options)))
    return dict(counts)


def run(data, output):
    payload = json.loads(data.read_text(encoding="utf-8"))
    if payload["status"] != "completed":
        raise ValueError("需要完整风险采集数据")
    tasks = payload["tasks"]
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("候选风险的父任务不唯一")
    output.mkdir(parents=True, exist_ok=False)
    folds = [tasks[start::4] for start in range(4)]
    counts = Counter()
    fold_results = []
    for fold, held in enumerate(folds):
        training = [task for i, part in enumerate(folds) if i != fold for task in part]
        result = evaluate(fit(training), held)
        counts.update(result)
        fold_results.append(dict(heldout_ids=[task["task_id"] for task in held], **result))
    gate = counts["recovered"] >= 3 and counts["introduced"] <= counts["recovered"] // 3
    if gate:
        net, center, scale = fit(tasks)
        torch.save(dict(weights=net.state_dict(), center=center, scale=scale,
                        data_sha256=sha256(data)), output / "ranker.pt")
    atomic_write_json(output / "report.json", dict(status="completed", overlap=0, result=dict(counts),
        arm_order=[row["arm"] for row in tasks[0]["rows"][0]["candidates"]], folds=fold_results,
        screening_passed=gate, source_sha256=sha256(Path(__file__)), data_sha256=sha256(data)))
    print(dict(counts), "screening_passed", gate, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.data, args.output)
