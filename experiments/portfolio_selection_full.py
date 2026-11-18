"""运行学习选轨完整300任务，逐回合提交并记录选轨耗时。"""

import argparse
from collections import Counter
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationBudget, ExplorationStore, exploration_lock
from experiments.future_reference_study import compare_episodes
from sim import VehicleConfig
from training.reporting import atomic_write_json


ROOT = Path("runs/verification")
SHORT_RUN = ROOT / "portfolio-selection-seed0-20261118"
SHORT_HOLDOUT = ROOT / "portfolio-selection-holdout-20261118"
TRAIN = ROOT / "portfolio-risk-data-20261118/data.json"
HEAD = ROOT / "portfolio-risk-fit-20261118/ranker.pt"
FROZEN = ROOT / "spatial-encoding-preflight-20261114-final-v2/report.json"
OFFICIAL = ROOT / "spatial-encoding-closed-loop-full-20261117/position.json"
PREFLIGHT = (55, 121, 265, 294)
OUTCOME_KEYS = ("meta", "success", "collision", "failure", "steps", "final_pos_err",
                "final_yaw_err", "portfolio_counts")


class StopRequested(RuntimeError):
    pass


class EvaluationBudget(ExplorationBudget):
    def __init__(self, limit, used, output):
        super().__init__(limit, used=used, progress_path=output / "execution.json")
        self.stop_file = output / "STOP"

    def check(self):
        if self.stop_file.exists():
            raise StopRequested("已收到停止请求，完成单元保留")
        super().check()


class TimedPortfolioSource(short.LearnedPortfolioSource):
    def __init__(self, *args):
        super().__init__(*args)
        self.call_ms = []

    def next_trajectory(self, state):
        before = time.perf_counter_ns()
        path, _ = super().next_trajectory(state)
        elapsed = (time.perf_counter_ns() - before) / 1e6
        self.call_ms.append(elapsed)
        return path, elapsed


def by_index(episodes):
    mapped = {row["meta"]["dataset_index"]: row for row in episodes}
    if len(mapped) != len(episodes):
        raise ValueError("任务索引重复")
    return mapped


def checked_inputs():
    baseline_path = paired.BASES[0]
    archive = paired.read(baseline_path)
    protocol = archive["evaluation"]
    if (archive["status"], protocol["control_seed"], protocol["controller_variant"],
        protocol["safety_mode"], protocol["max_steps"], protocol["replan_every"]) != (
            "completed", 0, "future", "none", 600, 10):
        raise ValueError("不是完整时间对齐 seed0 配对基线")
    baseline = by_index(archive["episodes"])
    if set(baseline) != set(range(300)) or protocol["selected_indices"] != list(range(300)):
        raise ValueError("父模型归档缺少完整300任务")
    short_expected = {}
    for directory in (SHORT_RUN, SHORT_HOLDOUT):
        report = paired.read(directory / "report.json")
        if report["status"] != "completed" or report["seed"] != 0 or not report["threshold_passed"]:
            raise ValueError("正式评测须使用已验证短测")
        short_expected.update(by_index(report["episodes"]))
    if len(short_expected) != 95:
        raise ValueError("短测配对身份不完整")
    training = paired.read(TRAIN)
    training_ids = {r["task_id"] for r in training["tasks"]}
    if training["status"] != "completed" or training_ids & {r["meta"]["task_id"] for r in baseline.values()}:
        raise ValueError("训练集合身份重合或未完成")

    data_path = Path(protocol["data"])
    frozen_hashes = paired.read(FROZEN)["code_sha256"]
    short_hashes = paired.read(SHORT_RUN / "plan.json")["hashes"]
    additional = [Path(__file__), FROZEN, OFFICIAL, SHORT_RUN / "report.json",
                  SHORT_RUN / "plan.json", SHORT_HOLDOUT / "report.json",
                  data_path.with_name("manifest.json"), Path("experiments/portfolio_risk_collection.py"),
                  Path("experiments/candidate_portfolio_study.py")]
    identity = {}
    for mapping in (frozen_hashes, short_hashes):
        for name, expected in mapping.items():
            path = Path(name).resolve()
            if short.sha256(path) != expected:
                raise ValueError(f"归档依赖已经变化：{path}")
            identity[str(path)] = expected
    identity.update({str(path.resolve()): short.sha256(path) for path in additional})
    return protocol, baseline, short_expected, identity


def latency_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(count=len(values), mean_ms=float(values.mean()), p50_ms=float(np.quantile(values, .5)),
                p95_ms=float(np.quantile(values, .95)), p99_ms=float(np.quantile(values, .99)),
                max_ms=float(values.max()), over_1000ms=int((values > 1000).sum()))


def outcome_report(baseline, rows, indices):
    summary = compare_episodes([baseline[i] for i in indices], rows, indices)
    timings = [ms for row in rows for ms in row["selection_ms"]]
    outcomes = Counter()
    selections = Counter()
    changes = Counter()
    scene_failures = {}
    for row in rows:
        before = baseline[row["meta"]["dataset_index"]]
        start, end = before["failure"] or "success", row["failure"] or "success"
        outcomes.update([end])
        selections.update(row["portfolio_counts"])
        changes.update([f"{start}->{end}"])
        scene = scene_failures.setdefault(row["meta"]["scene_name"], {"baseline": Counter(), "candidate": Counter()})
        scene["baseline"].update([start])
        scene["candidate"].update([end])
    aligned_success = summary["success"] >= summary["baseline_success"]
    target = len(indices) == 300 and summary["success"] >= 210 and summary["collision"] <= 30
    return dict(comparison=summary, outcomes=dict(outcomes), transitions=dict(changes),
                scene_outcomes=scene_failures, selected_candidates=dict(selections), latency=latency_summary(timings),
                joint_target_met=target, same_protocol_arrival_maintained=aligned_success)


def run(output, resume, preflight):
    protocol, baseline, short_expected, hashes = checked_inputs()
    indices = list(PREFLIGHT) if preflight else list(range(300))
    budget_seconds = 180 if preflight else 3300
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        execution = output / "execution.json"
        used = paired.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = EvaluationBudget(budget_seconds, used, output)
        plan_path = output / "plan.json"
        plan = dict(hashes=hashes, indices=indices, protocol=protocol, arm_order=list(short.ARMS),
                    preflight=preflight, budget_seconds=budget_seconds, threads=1,
                    torch_version=str(torch.__version__))
        if plan_path.exists():
            if paired.read(plan_path) != plan:
                raise ValueError("恢复计划与当前身份不一致")
        else:
            atomic_write_json(plan_path, plan)
        identity = {p: (Path(p).stat().st_mtime_ns, Path(p).stat().st_size) for p in hashes}

        def verify_identity():
            for path, (mtime, size) in identity.items():
                current = Path(path).stat()
                if (current.st_mtime_ns, current.st_size) != (mtime, size):
                    raise ValueError(f"正式输入执行中被修改：{path}")

        store = ExplorationStore(output, verify_identity, budget)
        path = Path(protocol["data"])
        data = DatasetGenerator.load(path)
        manifest = load_dataset_manifest(path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent = short.load_model_checkpoint(protocol["checkpoint"])
        if parent.model_config != protocol["model_config"]:
            raise ValueError("模型配置偏离归档")
        models = {"position": parent.model, "reflection": short.ReflectedPredictor(parent.model)}
        models.update({name: short.load_model_checkpoint(short.MODELS[name]).model
                       for name in short.ARMS if name not in models})
        predictors = [models[name] for name in short.ARMS]
        head = short.load_head(HEAD)

        def evaluate(index):
            controller = source = None

            def build_controller(**kwargs):
                nonlocal controller
                controller = short.FutureReferenceMPC(**kwargs)
                return controller

            def build_source(pipeline, model, budget):
                nonlocal source
                source = TimedPortfolioSource(pipeline, predictors, budget, controller, head, vehicle)
                return source

            with patch.object(paired, "FutureReferenceMPC", build_controller), patch.object(
                    paired, "BudgetedSource", build_source):
                row = paired.evaluate_case(index, data, manifest, vehicle, parent.model, protocol,
                                           baseline[index], budget)
            row["portfolio_counts"] = dict(source.counts)
            row["selection_ms"] = source.call_ms
            return row

        rows = []
        try:
            for index in indices:
                row, _ = store.execute(f"task-{index}", lambda _: evaluate(index))
                if row["meta"] != baseline[index]["meta"] or not row["selection_ms"]:
                    raise ValueError(f"结果身份或计时无效：{index}")
                if len(row["selection_ms"]) != sum(row["portfolio_counts"].values()):
                    raise ValueError(f"计时与选轨计数不一致：{index}")
                if index in short_expected and any(row[key] != short_expected[index][key] for key in OUTCOME_KEYS):
                    raise ValueError(f"计时入口未精确复现短测结果：{index}")
                rows.append(row)
                atomic_write_json(output / "progress.json", dict(
                    completed=len(rows), count=len(indices), success=sum(r["success"] for r in rows),
                    collision=sum(r["collision"] for r in rows), last_index=index))
                print(f"{len(rows)}/{len(indices)} task={index} result={row['failure'] or 'success'}", flush=True)
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", error=str(exc), episodes=rows))
            budget.save()
            raise
        else:
            report = outcome_report(baseline, rows, indices)
            report.update(status="completed", episodes=rows, preflight=preflight,
                          elapsed_seconds=budget.elapsed(), exact_short_replays=len(set(indices) & set(short_expected)))
            atomic_write_json(output / "report.json", report)
            print(report["comparison"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.resume, args.preflight)
