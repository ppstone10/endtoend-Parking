"""独立按300个已提交单元核验完整评测。"""

import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np

from experiments.exploration_store import verify_unit
from experiments.portfolio_selection_full import (
    OFFICIAL, OUTCOME_KEYS, SHORT_HOLDOUT, SHORT_RUN, TRAIN, by_index)
from experiments.reflected_prediction_study import BASES, read
from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


def exact_test(recovered, introduced):
    count = recovered + introduced
    tail = sum(math.comb(count, k) for k in range(min(recovered, introduced) + 1))
    return min(1., 2 * tail / 2**count)


def audit(root):
    report = read(root / "report.json")
    plan = read(root / "plan.json")
    if report["status"] != "completed" or plan["preflight"]:
        raise ValueError("仅核验已完成的300任务正式批次")
    for path, expected in plan["hashes"].items():
        if sha256(Path(path)) != expected:
            raise ValueError(f"冻结文件已改变：{path}")
    rows = by_index(report["episodes"])
    indices = list(range(300))
    if plan["indices"] != indices or list(rows) != indices or len(list((root / "units").glob("task-*/completed.json"))) != 300:
        raise ValueError("正式单元分母不是300")
    aligned = by_index(read(BASES[0])["episodes"])
    official = by_index(read(OFFICIAL)["episodes"])
    earlier = by_index(read(SHORT_RUN / "report.json")["episodes"] +
                       read(SHORT_HOLDOUT / "report.json")["episodes"])
    train = {r["task_id"] for r in read(TRAIN)["tasks"]}
    outcomes, transitions, by_scene = Counter(), Counter(), defaultdict(lambda: [Counter(), Counter()])
    selected_arms, switch_usage = Counter(), defaultdict(Counter)
    collision_recovered, collision_introduced, gains, losses = [], [], [], []
    timing = []
    for index in indices:
        row, _ = verify_unit(root / "units" / f"task-{index}")
        old = aligned[index]
        assert row == rows[index]
        assert row["meta"] == old["meta"] == official[index]["meta"]
        assert row["meta"]["task_id"] not in train
        assert row["success"] == (row["failure"] is None)
        assert row["collision"] == (row["failure"] == "collision")
        assert 1 <= row["steps"] <= plan["protocol"]["max_steps"]
        assert len(row["selection_ms"]) == sum(row["portfolio_counts"].values())
        assert len(row["selection_ms"]) == (row["steps"] - 1) // plan["protocol"]["replan_every"] + 1
        if index in earlier:
            assert all(row[k] == earlier[index][k] for k in OUTCOME_KEYS), index
        if set(row["portfolio_counts"]) == {"position"}:
            assert all(row[k] == old[k] for k in OUTCOME_KEYS if k != "portfolio_counts"), index
        current_label, old_label = row["failure"] or "success", old["failure"] or "success"
        outcomes.update([current_label])
        selected_arms.update(row["portfolio_counts"])
        switched = any(arm != "position" for arm in row["portfolio_counts"])
        switch_usage["switched" if switched else "retained"].update([current_label])
        transitions.update([f"{old_label}->{current_label}"])
        scene = by_scene[row["meta"]["scene_name"]]
        scene[0].update([old_label])
        scene[1].update([current_label])
        if old["collision"] and not row["collision"]:
            collision_recovered.append(index)
        if not old["collision"] and row["collision"]:
            collision_introduced.append(index)
        if row["success"] and not old["success"]:
            gains.append(index)
        if old["success"] and not row["success"]:
            losses.append(index)
        timing.extend(row["selection_ms"])
    candidate = report["comparison"]
    assert outcomes == report["outcomes"] and transitions == report["transitions"]
    assert (candidate["success"], candidate["collision"]) == (outcomes["success"], outcomes["collision"])
    assert candidate["gained"] == gains and candidate["lost"] == losses
    assert len(earlier) == report["exact_short_replays"] == 95
    values = np.asarray(timing)
    assert bool(np.isfinite(values).all()) and bool((values > 0).all())
    assert len(values) == report["latency"]["count"]
    assert np.quantile(values, .95) == report["latency"]["p95_ms"]
    assert np.count_nonzero(values > 1000) == report["latency"]["over_1000ms"]
    assert selected_arms == report["selected_candidates"]
    result = dict(
        status="passed", episodes=300, exact_short_replays=95, frozen_identity_files=len(plan["hashes"]),
        outcomes=outcomes, transitions=transitions,
        official=dict(success=sum(r["success"] for r in official.values()),
                      collision=sum(r["collision"] for r in official.values())),
        aligned=dict(success=sum(r["success"] for r in aligned.values()),
                     collision=sum(r["collision"] for r in aligned.values())),
        scene_outcomes={key: {"baseline": pair[0], "candidate": pair[1]} for key, pair in by_scene.items()},
        collision_recovered=collision_recovered, collision_introduced=collision_introduced,
        gains=gains, losses=losses,
        collision_paired_exact_p=exact_test(len(collision_recovered), len(collision_introduced)),
        success_paired_exact_p=exact_test(len(gains), len(losses)),
        selected_arms=selected_arms, episodes_by_switch_usage=switch_usage,
        joint_target_met=outcomes["success"] >= 210 and outcomes["collision"] <= 30,
        target_collision_gap=max(0, outcomes["collision"] - 30),
        latency=report["latency"], elapsed_seconds=report["elapsed_seconds"])
    atomic_write_json(root / "independent-review.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    summary = audit(args.output)
    print({key: summary[key] for key in ("outcomes", "scene_outcomes", "joint_target_met",
                                         "latency", "elapsed_seconds")})
