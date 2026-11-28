"""共享学生的阶段1：冻结纯神经组合的配对消融和分项计时。

不调用规划器；仅构造原传感器链路，几何真值只用于执行后判分。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from dataset.components import (_build_sensor_pipeline, assert_pipeline_matches_contract,
                                bev_contract_from_checkpoint)
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from experiments.portfolio_mpc_handoff import NominalPreviewMPC
from experiments.portfolio_previous_reference import preview_retained
from experiments.portfolio_remaining import select
from runtime import NetworkSource
from sim import VehicleConfig
from training.reporting import atomic_write_json


BASELINE = Path("runs/verification/portfolio-mpc-handoff-nominal-preview-full-20261118")
ARM_NAMES = ("position", "reflection", "position_short", "continued", "no_position")
VARIANTS = {
    "full": ARM_NAMES,
    **{f"drop-{name}": tuple(arm for arm in ARM_NAMES if arm != name)
       for name in ARM_NAMES[1:]},
    "position-only": ("position",),
}
EXACT_KEYS = (*full.OUTCOME_KEYS, "mpc_search")


class RunBudget:
    """正式任务可超过短检预算；由明确的人工运行文件启动。"""

    def __init__(self, output, seconds, used=0.):
        if not 0 < seconds <= 24 * 3600:
            raise ValueError("运行预算必须在(0,86400]秒")
        self.output, self.limit, self.used = Path(output), seconds, used
        self.started = time.perf_counter()

    def elapsed(self):
        return self.used + time.perf_counter() - self.started

    def save(self):
        atomic_write_json(self.output / "execution.json", dict(active_elapsed_seconds=self.elapsed()))

    def check(self):
        if (self.output / "STOP").exists():
            raise RuntimeError("收到STOP，完成单元保留；移除STOP后显式--resume")
        if self.elapsed() >= self.limit:
            raise TimeoutError("累计活动预算耗尽，不自动扩展预算")


def sensor_components(task, vehicle, *, model_config):
    """与原工厂相同的传感器构造，完全跳过未使用的HybridA*实例。"""
    contract = bev_contract_from_checkpoint(model_config)
    if (contract["target_channel"], contract["height_mode"], contract["camera_projection"]) != (
            "image", "semantic", "per_view_v2"):
        raise ValueError("只接受冻结的实际传感器BEV契约")
    pipeline = _build_sensor_pipeline(task, vehicle, geometry_target=False)
    assert_pipeline_matches_contract(pipeline, model_config)
    return None, pipeline


def checked_baseline():
    plan = paired.read(BASELINE / "plan.json")
    report = paired.read(BASELINE / "report.json")
    if (report.get("status") != "completed" or report.get("outcomes") != {"success": 282, "collision": 18}
            or plan["indices"] != list(range(300)) or plan["seed"] != 0
            or plan["protocol"].get("tracking_study") != "nominal_preview"
            or (plan["trigger"], plan["gap"]) != (.65, .35)):
        raise ValueError("需要冻结纯网络282/300基线，不能使用A*结果")
    rows = full.by_index(report["episodes"])
    if sorted(rows) != list(range(300)):
        raise ValueError("基线任务分母不完整")
    hashes = dict(plan["hashes"])
    dependencies = (BASELINE / "plan.json", BASELINE / "report.json", Path(__file__),
                    Path("dataset/components.py"), Path("experiments/exploration_store.py"),
                    Path("experiments/closed_loop_evaluation.py"),
                    Path(plan["protocol"]["data"]).with_name("manifest.json"))
    for name, expected in hashes.items():
        if short.sha256(Path(name)) != expected:
            raise ValueError(f"冻结基线摘要变化：{name}")
    hashes.update({str(path.resolve()): short.sha256(path) for path in dependencies})
    for index, row in rows.items():
        verified = verify_unit(BASELINE / "units" / f"task-{index}")
        if verified is None or verified[0] != row:
            raise ValueError(f"基线单元未完成或报告不一致：{index}")
    return plan, rows, hashes


@contextmanager
def timed(samples, name):
    before = time.perf_counter_ns()
    try:
        yield
    finally:
        samples[name].append((time.perf_counter_ns() - before) / 1e6)


class ProfiledMPC(NominalPreviewMPC):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.actual_compute_ms = []

    def compute(self, trajectory, state):
        if self.nominal_preview:
            return super().compute(trajectory, state)
        before = time.perf_counter_ns()
        try:
            return super().compute(trajectory, state)
        finally:
            self.actual_compute_ms.append((time.perf_counter_ns() - before) / 1e6)


class AblationSource(NetworkSource):
    """保留冻结条件启用、原门槛、重复主预演和上一轨迹语义。"""

    def __init__(self, pipeline, predictors, names, budget, mpc, head, vehicle):
        super().__init__(pipeline, predictors[0])
        self.predictors, self.names = predictors, names
        self.budget, self.mpc, self.head, self.vehicle = budget, mpc, head, vehicle
        self.counts, self.samples, self.call_ms = Counter(), defaultdict(list), []
        self.used_previous = False

    def _predict(self, model, name, bev, state):
        with timed(self.samples, f"network/{name}"):
            return short.predict_global(model, bev, state, self._goal)

    def _preview(self, state, path):
        with timed(self.samples, "mpc_preview"):
            return short.preview_candidate(self.mpc, state, path)

    def _features(self, returns, poses, path):
        return short.risk_features(returns, poses, self._goal, path,
                                   self.vehicle.length, self.vehicle.width)

    def _scores(self, features):
        with timed(self.samples, "risk_head"):
            return short.probabilities(*self.head, features)

    def next_trajectory(self, state):
        self.budget.check()
        before = time.perf_counter_ns()
        with timed(self.samples, "sensor_bev"):
            bev = self.sensor_pipeline.capture_bev(state.x, state.y, state.yaw)
        returns = short.occupied_in_world(bev, state)
        self.mpc.observe(returns, self.vehicle.length, self.vehicle.width, bev.resolution)
        with patch.object(self.mpc, "nominal_preview", True):
            parent = self._predict(self.predictors[0], self.names[0], bev, state)
            primary = self._features(returns, self._preview(state, parent), parent)
            selected, arm = parent, "position"
            if float(self._scores(primary[None])[0]) >= .65:
                paths = [parent] + [self._predict(model, name, bev, state)
                                    for name, model in zip(self.names[1:], self.predictors[1:], strict=True)]
                poses = [self._preview(state, path) for path in paths]
                features = np.stack([primary] + [self._features(returns, poses[i], path)
                                                 for i, path in enumerate(paths[1:], start=1)])
                chosen = select(features, self._scores(features), .65, .35)
                selected, arm = paths[chosen], self.names[chosen]
                previous = self.mpc._progress_traj
                if chosen == 0 and not self.used_previous and previous is not None:
                    with timed(self.samples, "previous_preview"):
                        retained_poses = preview_retained(self.mpc, state)
                    retained = self._features(returns, retained_poses, previous)
                    both = np.stack((primary, retained))
                    if select(both, self._scores(both), .65, .35) == 1:
                        selected, arm = previous, "previous"
        self.used_previous = arm == "previous"
        self.counts[arm] += 1
        elapsed = (time.perf_counter_ns() - before) / 1e6
        self.call_ms.append(elapsed)
        return selected, elapsed


def load_predictors(protocol, names):
    parent = short.load_model_checkpoint(protocol["checkpoint"])
    if parent.model_config != protocol["model_config"]:
        raise ValueError("主模型配置偏离冻结协议")
    models = {"position": parent.model}
    if "reflection" in names:
        models["reflection"] = short.ReflectedPredictor(parent.model)
    for name in names:
        if name not in models:
            loaded = short.load_model_checkpoint(short.MODELS[name])
            for key in ("dt", "max_horizon", "target_channel", "camera_projection", "height_mode"):
                if loaded.model_config[key] != protocol["model_config"][key]:
                    raise ValueError(f"候选输入/轨迹契约不一致：{name}/{key}")
            models[name] = loaded.model
    unique = [model for name, model in models.items() if name != "reflection"]
    parameters = sum(parameter.numel() for model in unique for parameter in model.parameters())
    weight_bytes = sum(parameter.numel() * parameter.element_size()
                       for model in unique for parameter in model.parameters())
    return parent.model, [models[name] for name in names], dict(
        trajectory_networks=len(unique), trajectory_parameters=parameters,
        trajectory_weight_bytes=weight_bytes, reflection_batch_size=2 if "reflection" in names else 0)


def latency(values):
    return full.latency_summary(values) if len(values) else {"count": 0}


def summarize(baseline, rows, indices):
    result = full.outcome_report(baseline, rows, indices)
    phases = defaultdict(list)
    for row in rows:
        for name, values in row["phase_ms"].items():
            phases[name].extend(values)
        phases["actual_mpc"].extend(row["actual_mpc_ms"])
    result["phase_latency"] = {name: latency(values) | {"total_ms": sum(values)}
                                for name, values in sorted(phases.items())}
    result["episode_wall_latency"] = latency([row["wall_seconds"] * 1000 for row in rows])
    # Strict inequalities: 210/300 or 30/300 do not meet >70%, <10%.
    result["joint_target_met"] = (len(indices) == 300 and
                                  sum(row["success"] for row in rows) / 300 > .70 and
                                  sum(row["collision"] for row in rows) / 300 < .10)
    return result


def run(output, variant, *, indices, seconds, resume=False, exclude=()):
    frozen, baseline, hashes = checked_baseline()
    names = VARIANTS[variant] if variant != "custom" else tuple(name for name in ARM_NAMES if name not in exclude)
    if names[0] != "position" or not set(exclude) <= set(ARM_NAMES[1:]):
        raise ValueError("主position不可删除，排除项必须是已知替代候选")
    if not indices or indices != sorted(set(indices)) or not set(indices) <= set(range(300)):
        raise ValueError("索引须为0..299的有序唯一子集")
    output = Path(output)
    plan = dict(schema="shared-planner-ablation-v1", hashes=hashes, baseline=str(BASELINE.resolve()),
                protocol=deepcopy(frozen["protocol"]), arm_names=list(names), variant=variant,
                indices=indices, seconds=seconds, formal=indices == list(range(300)),
                previous_reference_retained=True, no_planner_constructed=True)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        plan_path = output / "plan.json"
        if plan_path.exists():
            if paired.read(plan_path) != plan:
                raise ValueError("恢复身份变化，拒绝覆盖已有运行")
        else:
            atomic_write_json(plan_path, plan)
        identities = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns) for name in hashes}

        def verify():
            for name, identity in identities.items():
                stat = Path(name).stat()
                if (stat.st_size, stat.st_mtime_ns) != identity:
                    raise ValueError(f"运行中冻结输入变化：{name}")

        used = paired.read(output / "execution.json")["active_elapsed_seconds"] if resume else 0.
        budget = RunBudget(output, seconds, used)
        store = ExplorationStore(output, verify, budget)
        protocol = frozen["protocol"]
        data = DatasetGenerator.load(Path(protocol["data"]))
        manifest = load_dataset_manifest(Path(protocol["data"]))
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent, predictors, model_size = load_predictors(protocol, names)
        head = short.load_head(full.HEAD)
        model_size["risk_parameters"] = sum(parameter.numel() for parameter in head[0].parameters())

        def evaluate(index):
            source = controller = None

            def build_controller(**kwargs):
                nonlocal controller
                controller = ProfiledMPC(**kwargs)
                return controller

            def build_source(pipeline, _model, budget):
                nonlocal source
                source = AblationSource(pipeline, predictors, names, budget, controller, head, vehicle)
                return source

            before = time.perf_counter()
            with (patch.object(paired, "FutureReferenceMPC", build_controller),
                  patch.object(paired, "BudgetedSource", build_source),
                  patch.object(paired, "build_task_components", sensor_components)):
                row = paired.evaluate_case(index, data, manifest, vehicle, parent, protocol, baseline[index], budget)
            row.update(portfolio_counts=dict(source.counts), mpc_search=dict(controller.search_counts),
                       selection_ms=source.call_ms, phase_ms=dict(source.samples),
                       actual_mpc_ms=controller.actual_compute_ms, wall_seconds=time.perf_counter() - before)
            if names == ARM_NAMES and any(row[key] != baseline[index][key] for key in EXACT_KEYS):
                raise ValueError(f"完整组合未精确复现冻结基线：{index}")
            return row

        rows = []
        try:
            for index in indices:
                row, _ = store.execute(f"task-{index}", lambda _, i=index: evaluate(i))
                rows.append(row)
                atomic_write_json(output / "progress.json", dict(completed=len(rows), count=len(indices),
                    success=sum(r["success"] for r in rows), collision=sum(r["collision"] for r in rows)))
                print(variant, index, row["failure"] or "success", flush=True)
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", error=str(exc), episodes=rows))
            budget.save()
            raise
        report = summarize(baseline, rows, indices)
        report.update(status="completed", episodes=rows, model_size=model_size,
                      elapsed_seconds=budget.elapsed(), formal=plan["formal"])
        atomic_write_json(output / "report.json", report)
        budget.save()
    return report


def audit(output):
    output = Path(output)
    plan, report = paired.read(output / "plan.json"), paired.read(output / "report.json")
    frozen, baseline, hashes = checked_baseline()
    if plan["hashes"] != hashes or report["status"] != "completed":
        raise ValueError("计划身份变化或运行未完成")
    indices = plan["indices"]
    names = tuple(plan["arm_names"])
    if (plan.get("schema") != "shared-planner-ablation-v1"
            or plan["protocol"] != frozen["protocol"]
            or plan.get("baseline") != str(BASELINE.resolve())
            or not indices or indices != sorted(set(indices))
            or not set(indices) <= set(range(300))
            or plan["formal"] != (indices == list(range(300)))
            or report["formal"] != plan["formal"]
            or not 0 < plan["seconds"] <= 86400
            or not plan.get("no_planner_constructed") or not plan.get("previous_reference_retained")
            or names != tuple(name for name in ARM_NAMES if name in names) or names[0] != "position"
            or plan["variant"] not in (*VARIANTS, "custom")
            or (plan["variant"] != "custom" and names != VARIANTS[plan["variant"]])):
        raise ValueError("协议/分母/候选身份不一致")
    rows = report["episodes"]
    if [r["meta"]["dataset_index"] for r in rows] != plan["indices"]:
        raise ValueError("任务索引/分母不一致")
    units = sorted((output / "units").glob("task-*/completed.json"))
    if len(units) != len(rows):
        raise ValueError("完成单元数量不一致")
    for row in rows:
        index = row["meta"]["dataset_index"]
        verified = verify_unit(output / "units" / f"task-{index}")
        if verified is None or verified[0] != row or row["meta"] != baseline[index]["meta"]:
            raise ValueError(f"单元摘要/任务身份不一致：{index}")
        if plan["arm_names"] == list(ARM_NAMES) and any(row[k] != baseline[index][k] for k in EXACT_KEYS):
            raise ValueError(f"完整组合终态漂移：{index}")
        if (set(row["portfolio_counts"]) - set(plan["arm_names"]) - {"previous"}
                or sum(row["portfolio_counts"].values()) != len(row["selection_ms"])
                or len(row["actual_mpc_ms"]) != row["steps"]
                or row["mpc_search"].get("solves", 0) != row["steps"]
                or any(not np.isfinite(value) or value < 0 for values in
                       [row["selection_ms"], row["actual_mpc_ms"], *row["phase_ms"].values()]
                       for value in values)):
            raise ValueError(f"调用计数/候选边界不一致：{index}")
    summary = summarize(baseline, rows, plan["indices"])
    if any(report[key] != value for key, value in summary.items()):
        raise ValueError("汇总与逐任务原始证据不一致")
    result = dict(status="verified", formal=plan["formal"], variant=plan["variant"],
                  count=len(rows), protected_lost=summary["comparison"]["lost"],
                  strict_basic_target_met=summary["joint_target_met"],
                  plan_sha256=short.sha256(output / "plan.json"),
                  report_sha256=short.sha256(output / "report.json"))
    atomic_write_json(output / "independent-review.json", result)
    print(result, flush=True)
    return plan, report


def pruning_review(root):
    """只提出经过正式逐一消融的候选；联合删除仍需额外闭环验证。"""
    root = Path(root)
    reports = {}
    for variant in VARIANTS:
        plan, report = audit(root / variant)
        if not plan["formal"] or plan["variant"] != variant or tuple(plan["arm_names"]) != VARIANTS[variant]:
            raise ValueError("剪枝评审需要六组完整300任务，不能用短检")
        reports[variant] = report
    candidates = []
    reference = reports["full"]
    for variant, report in reports.items():
        comparison = report["comparison"]
        candidates.append(dict(variant=variant, arm_names=list(VARIANTS[variant]),
            success=comparison["success"], collision=comparison["collision"], lost=comparison["lost"],
            gained=comparison["gained"], by_scene=comparison["by_scene"],
            selection_latency=report["latency"], model_size=report["model_size"],
            measured_mean_speedup=reference["latency"]["mean_ms"] / report["latency"]["mean_ms"],
            eligible=not comparison["lost"] and comparison["collision"] <= reference["comparison"]["collision"]))
    eligible = [row for row in candidates if row["eligible"]]
    recommended = min(eligible, key=lambda row: (len(row["arm_names"]), row["selection_latency"]["mean_ms"]))
    result = dict(status="reviewed", variants=candidates, recommended_measured_variant=recommended["variant"],
                  approved_arm_names=recommended["arm_names"],
                  independent_deletions_are_not_joint_evidence=True,
                  note="仅推荐已完整测量的组合；更多联合删除需新增custom正式配对，不能拼接消融成绩")
    atomic_write_json(root / "pruning-review.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "audit", "prune"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--variant", choices=(*VARIANTS, "custom"), default="full")
    parser.add_argument("--exclude", nargs="*", default=[], choices=ARM_NAMES[1:])
    parser.add_argument("--indices", nargs="+", type=int)
    parser.add_argument("--seconds", type=float, default=10800)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "check":
        plan, rows, hashes = checked_baseline()
        print(dict(baseline_success=sum(row["success"] for row in rows.values()), count=len(rows),
                   frozen_files=len(hashes), old_elapsed_seconds=paired.read(BASELINE / "report.json")["elapsed_seconds"],
                   protocol=plan["protocol"]["model_config"]), flush=True)
        return
    if args.output is None:
        parser.error("需要--output")
    if args.action == "audit":
        audit(args.output)
    elif args.action == "prune":
        print(pruning_review(args.output), flush=True)
    else:
        if args.exclude and args.variant != "custom":
            parser.error("--exclude仅用于custom")
        run(args.output, args.variant, indices=args.indices if args.indices is not None else list(range(300)),
            seconds=args.seconds, resume=args.resume, exclude=args.exclude)


if __name__ == "__main__":
    main()
