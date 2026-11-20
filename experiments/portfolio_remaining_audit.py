"""复核补强评测的已提交任务、配对结果和阶段达标状态。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.exploration_store import verify_unit
from experiments.portfolio_remaining import OLD
from experiments.portfolio_selection_full import OUTCOME_KEYS, by_index, latency_summary
from experiments.reflected_prediction_study import BASES, read
from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


def audit(root, screen=None):
    plan, report = read(root / "plan.json"), read(root / "report.json")
    if report["status"] != "completed" or plan["seed"] != 0:
        raise ValueError("需要完整、同seed0已完成归档")
    if any(sha256(Path(name)) != digest for name, digest in plan["hashes"].items()):
        raise ValueError("冻结输入身份变化")
    indices = plan["indices"]
    old = by_index(read(OLD)["episodes"])
    aligned = by_index(read(BASES[0])["episodes"])
    rows = by_index(report["episodes"])
    shared = {} if screen is None else by_index(read(screen / "report.json")["episodes"])
    if list(rows) != indices or len(list((root / "units").glob("task-*/completed.json"))) != len(indices):
        raise ValueError("回合分母或顺序错误")
    if plan["mode"] == "full" and indices != list(range(300)):
        raise ValueError("完整评测必须覆盖0至299")
    outcomes, transitions, counts = Counter(), Counter(), Counter()
    scenes, before = defaultdict(Counter), defaultdict(Counter)
    timings, gained, lost, fixed, new = [], [], [], [], []
    for i in indices:
        row, _ = verify_unit(root / "units" / f"task-{i}")
        assert row == rows[i] and row["meta"] == old[i]["meta"] == aligned[i]["meta"]
        if i in shared:
            assert all(row[key] == shared[i][key] for key in OUTCOME_KEYS), i
        if set(row["portfolio_counts"]) == {"position"}:
            assert all(row[k] == aligned[i][k] for k in OUTCOME_KEYS if k != "portfolio_counts"), i
        prev, cur = old[i]["failure"] or "success", row["failure"] or "success"
        assert row["success"] == (cur == "success") and row["collision"] == (cur == "collision")
        assert len(row["selection_ms"]) == sum(row["portfolio_counts"].values()) > 0
        timings.extend(row["selection_ms"])
        counts.update(row["portfolio_counts"])
        outcomes.update([cur])
        transitions.update([f"{prev}->{cur}"])
        scene = row["meta"]["scene_name"]
        scenes[scene].update([cur])
        before[scene].update([prev])
        if prev != cur and cur == "success":
            gained.append(i)
        if prev != cur and prev == "success":
            lost.append(i)
        if prev != cur and prev == "collision":
            fixed.append(i)
        if prev != cur and cur == "collision":
            new.append(i)
    assert np.isfinite(timings).all() and (np.asarray(timings) > 0).all()
    assert outcomes == report["outcomes"] and transitions == report["transitions"]
    assert latency_summary(timings) == report["latency"]
    assert counts == report["selected_candidates"]
    assert gained == report["comparison"]["gained"] and lost == report["comparison"]["lost"]
    result = dict(status="passed", count=len(indices), previous=dict(Counter(
        old[i]["failure"] or "success" for i in indices)), outcomes=dict(outcomes),
        transitions=dict(transitions), recovered_collision_ids=fixed, introduced_collision_ids=new,
        gained=gained, lost=lost, by_scene={s: dict(previous=before[s], candidate=scenes[s]) for s in scenes},
        exact_screen_replays=len(shared), frozen_files=len(plan["hashes"]),
        qualified=len(indices) == 300 and outcomes["success"] >= 268 and outcomes["collision"] <= 30,
        counts=dict(counts), latency=report["latency"], elapsed_seconds=report["elapsed_seconds"])
    atomic_write_json(root / "independent-review.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--screen", type=Path)
    args = cli.parse_args()
    result = audit(args.output, args.screen)
    print({name: result[name] for name in ("count", "previous", "outcomes", "gained", "lost",
                                         "qualified", "latency", "elapsed_seconds")})
