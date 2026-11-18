"""有界复核参考时间对齐；不注册默认控制器，不按几何选择动作。"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import time
from unittest.mock import patch

import torch

from controller import MPCController
from experiments import closed_loop_evaluation as evaluation
from experiments.component_capture import VerificationBudget
from experiments.future_reference_mpc import FutureReferenceMPC
from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


def compare_episodes(baseline, candidate, indices):
    """强制相同任务身份、分母与容差后，报告全部成功转移。"""
    def index_rows(rows):
        result = {r["meta"]["dataset_index"]: r for r in rows}
        if len(result) != len(rows) or set(result) != set(indices):
            raise ValueError("回合索引重复或分母不一致")
        return result

    old, new = index_rows(baseline), index_rows(candidate)
    scenes = {}
    for index in indices:
        if old[index]["meta"] != new[index]["meta"]:
            raise ValueError(f"任务身份或容差漂移：{index}")
        scene = old[index]["meta"]["scene_name"]
        group = scenes.setdefault(scene, dict(count=0, baseline_success=0, success=0,
                                              baseline_collision=0, collision=0))
        group["count"] += 1
        for prefix, rows in (("baseline_", old), ("", new)):
            for key in ("success", "collision"):
                group[prefix+key] += int(rows[index][key])
    return dict(count=len(indices),
        baseline_success=sum(r["success"] for r in old.values()),
        success=sum(r["success"] for r in new.values()),
        baseline_collision=sum(r["collision"] for r in old.values()),
        collision=sum(r["collision"] for r in new.values()),
        gained=[i for i in indices if not old[i]["success"] and new[i]["success"]],
        lost=[i for i in indices if old[i]["success"] and not new[i]["success"]],
        by_scene=scenes)


def run_study(baseline, output, indices, seeds, seconds=600):
    max_tasks = 300 if len(seeds) == 1 else 60
    if (not indices or len(indices) > max_tasks or len(set(indices)) != len(indices)
            or not seeds or len(seeds) > 3 or len(set(seeds)) != len(seeds)
            or any(s < 0 for s in seeds) or not 0 < seconds <= 1500):
        raise ValueError("单seed至多300任务、多seed至多60任务；要求唯一非负seed和至多1500秒预算")
    baseline, output = Path(baseline), Path(output)
    archived = json.loads(baseline.read_text(encoding="utf-8"))
    protocol = archived["evaluation"]
    if (archived["status"] != "completed" or protocol["safety_mode"] != "none"
            or protocol.get("controller_variant", "native") != "native"
            or protocol["model_config"]["stop_threshold"] != .5
            or Path(protocol["checkpoint"]).name != "last.pt"):
        raise ValueError("只接受完整无干预raw last stop0.5基线")
    selected = [r for r in archived["episodes"] if r["meta"]["dataset_index"] in indices]
    compare_episodes(selected, selected, indices)
    sources = [baseline, Path(protocol["data"]), Path(protocol["checkpoint"]),
               Path("controller/mpc.py"), Path(evaluation.__file__),
               Path(__file__), Path("experiments/future_reference_mpc.py")]
    output.mkdir(parents=True, exist_ok=False)
    plan = dict(indices=indices, seeds=seeds, budget_seconds=seconds,
                source_sha256={str(p.resolve()): sha256(p) for p in sources},
                protocol=protocol, default_controller_changed=False,
                geometry_usage="original_episode_scoring_only",
                gate="both_seeds_success_increase_and_collision_decrease; report_all_regressions")
    atomic_write_json(output / "plan.json", plan)
    report = dict(status="running", results={}, plan=plan, global_quality_qualified=False)
    atomic_write_json(output / "report.json", report)
    budget = VerificationBudget(seconds)
    try:
        for seed in seeds:
            reports = {}
            for variant, cls in (("native", MPCController), ("future", FutureReferenceMPC)):
                budget.check()
                if variant == "native" and seed == protocol["control_seed"]:
                    reports[variant] = selected
                    atomic_write_json(output / f"seed-{seed}-native-reused.json",
                        dict(archive=str(baseline.resolve()), episodes=selected))
                    continue

                def make_controller(*args, **kwargs):
                    controller = cls(*args, **kwargs)
                    compute = controller.compute

                    def checked_compute(*compute_args, **compute_kwargs):
                        budget.check()
                        return compute(*compute_args, **compute_kwargs)

                    controller.compute = checked_compute
                    return controller

                def progress(n, total, result):
                    budget.check()
                    print(seed, variant, n, total, result.meta["dataset_index"],
                          result.success, result.failure, flush=True)

                with patch.object(evaluation, "MPCController", make_controller), patch.object(
                        evaluation, "select_evaluation_indices", return_value=indices):
                    actual = evaluation.run_dataset_network_evaluation(
                        protocol["data"], protocol["checkpoint"], samples=len(indices),
                        selection="head", max_steps=protocol["max_steps"],
                        replan_every=protocol["replan_every"], control_seed=seed,
                        safety_mode="none", progress=progress)
                actual["evaluation"]["controller_variant"] = variant
                atomic_write_json(output / f"seed-{seed}-{variant}.json", actual)
                reports[variant] = actual["episodes"]
            report["results"][str(seed)] = compare_episodes(reports["native"], reports["future"], indices)
            atomic_write_json(output / "report.json", report)
        report["short_panel_gate_passed"] = all(
            r["success"] > r["baseline_success"] and r["collision"] < r["baseline_collision"]
            for r in report["results"].values())
        report["status"] = "completed"
        print(json.dumps(report["results"], ensure_ascii=False), flush=True)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - budget.started
        atomic_write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--seconds", type=float, default=600)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run_study(args.baseline, args.output, args.indices, args.seeds, args.seconds)
