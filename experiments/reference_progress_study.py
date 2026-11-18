"""对已归档的时间对齐基线执行有界配对仿真。"""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from experiments import closed_loop_evaluation as evaluation
from experiments.component_capture import VerificationBudget
from experiments.future_reference_study import compare_episodes
from experiments import reference_progress
from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


VARIANTS = {
    "issue_start": reference_progress.StartAtIssueMPC,
    "clock": reference_progress.ClockProgressMPC,
}


def run_study(baseline, output, indices, variants, seconds):
    archive = json.loads(baseline.read_text(encoding="utf-8"))
    protocol = archive["evaluation"]
    if (archive["status"] != "completed" or protocol.get("controller_variant") != "future"
            or protocol["safety_mode"] != "none" or protocol["model_config"]["stop_threshold"] != .5):
        raise ValueError("需要已完成、无干预的时间对齐基线")
    if len(set(indices)) != len(indices) or not indices or seconds <= 0:
        raise ValueError("任务索引须唯一且非空，预算须为正")
    selected = [row for row in archive["episodes"] if row["meta"]["dataset_index"] in set(indices)]
    compare_episodes(selected, selected, indices)
    sources = [baseline, protocol["data"], protocol["checkpoint"], __file__,
               reference_progress.__file__, evaluation.__file__,
               "controller/mpc.py", "experiments/future_reference_mpc.py"]
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", indices=indices, variants=variants, budget_seconds=seconds,
                  evaluation=protocol, sha256={str(path): sha256(Path(path)) for path in sources},
                  results={})
    budget = VerificationBudget(seconds)
    try:
        for variant in variants:
            controller = VARIANTS[variant]

            def make_controller(**kwargs):
                mpc = controller(**kwargs)
                compute = mpc.compute

                def budgeted_compute(trajectory, state):
                    budget.check()
                    return compute(trajectory, state)

                mpc.compute = budgeted_compute
                return mpc

            def progress(n, total, result):
                print(variant, n, total, result.meta["dataset_index"], result.success,
                      result.failure, flush=True)

            with patch.object(evaluation, "MPCController", make_controller), patch.object(
                    evaluation, "select_evaluation_indices", return_value=indices):
                result = evaluation.run_dataset_network_evaluation(
                    protocol["data"], protocol["checkpoint"], samples=len(indices), selection="head",
                    max_steps=protocol["max_steps"], replan_every=protocol["replan_every"],
                    control_seed=protocol["control_seed"], safety_mode="none", progress=progress)
            result["evaluation"]["controller_variant"] = variant
            atomic_write_json(output / f"{variant}.json", result)
            report["results"][variant] = compare_episodes(selected, result["episodes"], indices)
        report["status"] = "completed"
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
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seconds", type=float, default=300)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run_study(args.baseline, args.output, args.indices, args.variants, args.seconds)
