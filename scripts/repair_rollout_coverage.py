"""训练域沿程覆盖修复的1800秒内配对试验；不改默认模型。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from dataset import DatasetGenerator
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.component_capture import VerificationBudget
from experiments.rollout_coverage_data import build_focus_datasets, select_training_cohort, subset_dataset
from experiments.rollout_coverage_execution import compare_training_results, evaluate_training_tasks
from experiments.rollout_coverage_fit import run_paired_fit
from scripts.preflight_spatial_encoding import sha256
from sim import VehicleConfig
from training.checkpoint import load_model_checkpoint
from training.reporting import atomic_write_json


def run(output, seconds=1800):
    if not 0 < seconds <= 1800:
        raise ValueError("本入口只允许不超过1800秒的短试验")
    import json
    preflight = json.loads((ROOT / "runs/verification/spatial-encoding-preflight-20261114-final-v2/report.json").read_text("utf-8"))
    for rel, digest in preflight["code_sha256"].items():
        if sha256(ROOT / rel) != digest:
            raise ValueError("冻结核心源码改变：" + rel)
    data_path = ROOT / "runs/verification/surround-target-rebuild-lineage-20261027/train/train-balanced.npz"
    checkpoint = ROOT / "runs/training/spatial-encoding-ab-20261114/position/last.pt"
    launch = json.loads((ROOT / "runs/verification/spatial-encoding-closed-loop-full-20261117/launch.json").read_text("utf-8"))
    parent_sha = sha256(checkpoint)
    if launch["checkpoint_sha256"].get(str(checkpoint.relative_to(ROOT))) != parent_sha:
        raise ValueError("正式父模型身份不匹配")
    data_sha = sha256(data_path)
    if not any(item["sha256"] == data_sha for item in preflight["inputs"].values()):
        raise ValueError("训练数据不属于冻结来源")
    output.mkdir(parents=True, exist_ok=False)
    budget = VerificationBudget(seconds)
    report = dict(status="running", full_training=False, automatic_deployment=False,
                  source_sha256=data_sha, checkpoint_sha256=parent_sha,
                  core_sha256=preflight["code_sha256"],
                  experiment_sha256={str(path.relative_to(ROOT)): sha256(path) for path in
                    [Path(__file__), *(ROOT / "experiments" / name for name in
                     ("rollout_coverage_data.py", "rollout_coverage_fit.py", "rollout_coverage_execution.py"))]})
    try:
        data = DatasetGenerator.load(data_path)
        manifest = load_dataset_manifest(data_path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        loaded = load_model_checkpoint(checkpoint)
        cohort = select_training_cohort(data["task_meta"])
        report["cohort"] = cohort
        atomic_write_json(output / "plan.json", report)
        focus = build_focus_datasets(data, manifest, vehicle, loaded.model_config, cohort,
                                     output, budget, data_sha)
        replay = subset_dataset(data, cohort["replay"])
        started = time.perf_counter()
        baseline = evaluate_training_tasks(loaded.model, loaded.model_config, data, manifest, vehicle,
                         cohort["evaluation"], output / "baseline-evaluation", budget)
        evaluation_seconds = time.perf_counter()-started
        del loaded
        checkpoints = run_paired_fit(checkpoint, focus, replay, output, budget, evaluation_seconds)
        outcomes = {}
        for arm, path in checkpoints.items():
            candidate = load_model_checkpoint(path)
            outcomes[arm] = evaluate_training_tasks(candidate.model, candidate.model_config,
                data, manifest, vehicle, cohort["evaluation"], output / f"{arm}-evaluation", budget)
        report.update(status="completed", results=compare_training_results(baseline,
                      outcomes["control"], outcomes["coverage"]),
                      checkpoints={arm: str(path) for arm, path in checkpoints.items()})
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter()-budget.started
        atomic_write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=1800)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.output, args.seconds)
    print("COMPLETED", report["results"], flush=True)


if __name__ == "__main__":
    main()
