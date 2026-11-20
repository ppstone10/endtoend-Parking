"""核验冻结证据并回放S4/S8失败和原成功面板；不改变在线策略。"""

import argparse
from collections import Counter
import importlib.util
from pathlib import Path

import torch

from dataset import DatasetGenerator
from experiments import portfolio_continuation as continuation
from experiments import portfolio_preference_data as preference_data
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


BASE = continuation.BASE
GEOMETRY = full.ROOT / "portfolio-s4-direction-20261119"
BRANCHES = full.ROOT / "portfolio-continuation-oracle-20261119"
S8_BRANCHES = full.ROOT / "portfolio-s8-complete-branch-audit-20261119"
HISTORY = tuple(full.ROOT / name / "report.json" for name in (
    "portfolio-continuation-benefit-full-20261119",
    "portfolio-single-intervention-20261119",
    "portfolio-arrival-value-panel-20261119",
    "portfolio-preference-focus-20261119",
))
BUDGET_SECONDS = 1800


def verify_hashes(hashes):
    for name, digest in hashes.items():
        if short.sha256(Path(name)) != digest:
            raise ValueError(f"冻结输入漂移：{name}")


def verified_archive(root, report_name, row_key, index_key):
    """同时核对冻结源码/输入和各完成单元，不信任汇总数字。"""
    plan = paired.read(root / "plan.json")
    verify_hashes(plan["hashes"])
    report = paired.read(root / report_name)
    if report["status"] != "completed":
        raise ValueError(f"归档未完成：{root}")
    rows = report[row_key]
    indices = [r[index_key] if index_key != "meta" else r["meta"]["dataset_index"] for r in rows]
    if len(set(indices)) != len(indices) or set(indices) != set(plan["indices"]):
        raise ValueError(f"归档分母错误：{root}")
    if len(list((root / "units").glob("task-*/completed.json"))) != len(indices):
        raise ValueError(f"归档完成单元分母错误：{root}")
    for index, row in zip(indices, rows, strict=True):
        restored = verify_unit(root / "units" / f"task-{index}")
        if restored is None or restored[0] != row:
            raise ValueError(f"完成单元与报告不符：{root} #{index}")
    return plan, {i: r for i, r in zip(indices, rows, strict=True)}


def select_controls(baseline, failures, historical_losses):
    controls = {i for i, r in baseline.items() if r["success"] and (
        r["meta"]["scene_name"] == "S8_weigh_station" or i in historical_losses)}
    controls.update(i for i in (171, 183, 188, 205) if baseline[i]["success"])
    for index in failures:
        meta = baseline[index]["meta"]
        pool = [i for i, r in baseline.items() if r["success"] and
                r["meta"]["scene_name"] == meta["scene_name"]]
        controls.add(min(pool, key=lambda i: (
            sum(baseline[i]["meta"][k] != meta[k] for k in ("task_type", "maneuver", "noise_level")),
            abs(i - index), i)))
    for scene in sorted({r["meta"]["scene_name"] for r in baseline.values()}):
        controls.add(min(i for i, r in baseline.items() if r["success"] and r["meta"]["scene_name"] == scene))
    return sorted(controls)


def describe_branches(task):
    witnesses = []
    for frame in sorted(task["frames"], key=lambda f: f["step"]):
        options = frame["candidates"]
        selected = next(c for c in options if c["arm"] == frame["selected"])
        if selected["success"]:
            raise ValueError("原失败分支被错误标记为成功")
        parent = next(c for c in options if c["arm"] == "position")
        for c in options:
            if c["success"]:
                barriers = []
                if parent["score"] < .65:
                    barriers.append("below_parent_trigger")
                if c["score"] > parent["score"] - .35:
                    barriers.append("insufficient_risk_gap")
                if c["features"][9] < max(.08, .3 * parent["features"][9]):
                    barriers.append("insufficient_movement")
                witnesses.append(dict(step=frame["step"], arm=c["arm"],
                    selected=frame["selected"], parent_score=parent["score"], score=c["score"],
                    suffix_steps=c["steps"], gate_barriers=barriers,
                    note="门槛为诊断描述；上一段轨迹另有参评顺序与资格约束"))
    return dict(checked_windows=len(task["frames"]),
        checked_branches=sum(len(f["candidates"]) for f in task["frames"]),
        recoverable_in_sample=bool(witnesses),
        earliest_verified_sample_step=min((w["step"] for w in witnesses), default=None),
        successful_witnesses=witnesses,
        limitation="最早已验证采样时点不是全回合最早可恢复时点；无成功见证不代表物理无解")


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    base_plan, baseline = verified_archive(BASE, "report.json", "episodes", "meta")
    if set(baseline) != set(range(300)) or Counter(r["failure"] or "success" for r in baseline.values()) != {
            "success": 282, "collision": 18}:
        raise ValueError("不是冻结282/18完整基线")
    failures = sorted(i for i, r in baseline.items() if r["collision"] and
                      r["meta"]["scene_name"] in ("S4_dump_area", "S8_weigh_station"))
    if Counter(baseline[i]["meta"]["scene_name"] for i in failures) != {
            "S4_dump_area": 11, "S8_weigh_station": 2}:
        raise ValueError("目标失败集错误")
    archives = [(GEOMETRY, "result.json", "rows"), (BRANCHES, "report.json", "tasks"),
                (S8_BRANCHES, "report.json", "tasks")]
    hashes = dict(base_plan["hashes"])
    evidence = {}
    for root, filename, key in archives:
        plan, rows = verified_archive(root, filename, key, "index")
        for name, digest in plan["hashes"].items():
            if name in hashes and hashes[name] != digest:
                raise ValueError(f"归档来源冲突：{name}")
            hashes[name] = digest
        evidence[root.name] = rows
        for path in (root / "plan.json", root / filename):
            hashes[str(path.resolve())] = short.sha256(path)
    losses = set()
    for path in HISTORY:
        losses.update(paired.read(path)["comparison"]["lost"])
        hashes[str(path.resolve())] = short.sha256(path)
    controls = select_controls(baseline, failures, losses)
    attribution = []
    for index in failures:
        s4 = baseline[index]["meta"]["scene_name"] == "S4_dump_area"
        branch = evidence[(BRANCHES if s4 else S8_BRANCHES).name][index]
        if branch["task_id"] != baseline[index]["meta"]["task_id"] or not branch["collision"]:
            raise ValueError(f"分支任务身份错误：{index}")
        geometry = evidence[GEOMETRY.name].get(index) if s4 else None
        attribution.append(dict(index=index, task_id=branch["task_id"], scene=branch["scene"],
            geometry_signature=None if geometry is None else geometry["collision_signature"],
            first_mpc_risk_step=None if geometry is None else geometry["first_risk"],
            branch_source=str((BRANCHES if s4 else S8_BRANCHES) / "report.json"),
            **describe_branches(branch)))
    for path in (BASE / "plan.json", BASE / "report.json", Path(__file__),
                 Path(continuation.__file__), Path(preference_data.__file__)):
        hashes[str(path.resolve())] = short.sha256(path)
    replay_order = [293, max((i for i in failures if i != 293), key=lambda i: baseline[i]["steps"]),
                    max(controls, key=lambda i: baseline[i]["steps"])]
    replay_order += sorted((set(failures) | set(controls)) - set(replay_order))
    plan = dict(task="T-211725", protocol=base_plan["protocol"], hashes=hashes,
                failure_indices=failures, control_indices=controls, indices=replay_order,
                protected_success_indices=[i for i, r in baseline.items() if r["success"]],
                budget_seconds=BUDGET_SECONDS)
    path = output / "plan.json"
    if path.exists() and paired.read(path) != plan:
        raise ValueError("禁止覆盖不同的冻结计划")
    if not path.exists():
        atomic_write_json(path, plan)
        atomic_write_json(output / "archive-attribution.json", dict(tasks=attribution,
            baseline_units_verified=300, branch_units_verified=sum(len(v) for k, v in evidence.items()
                if k != GEOMETRY.name), geometry_units_verified=len(evidence[GEOMETRY.name])))
    return plan, baseline


def load_geometry_replay():
    path = GEOMETRY / "study.py"
    spec = importlib.util.spec_from_file_location("frozen_s4_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.replay


def run(output, preflight=False):
    plan, baseline = prepare(output)
    with exploration_lock(output):
        progress = output / "execution.json"
        used = paired.read(progress)["active_elapsed_seconds"] if progress.exists() else 0.
        budget = full.EvaluationBudget(BUDGET_SECONDS, used, output)
        identities = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns)
                      for name in plan["hashes"]}

        def check_identity():
            for name, expected in identities.items():
                current = Path(name).stat()
                if (current.st_size, current.st_mtime_ns) != expected:
                    raise ValueError(f"运行期间冻结输入变化：{name}")

        store = ExplorationStore(output, check_identity, budget)
        protocol = plan["protocol"]
        data = DatasetGenerator.load(Path(protocol["data"]))
        manifest = load_dataset_manifest(Path(protocol["data"]))
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        _, models, head = preference_data.load_models(protocol)
        geometry_replay = load_geometry_replay()
        chosen = plan["indices"][:3] if preflight else plan["indices"]
        try:
            for index in chosen:
                def evaluate(_attempt):
                    if index in plan["failure_indices"]:
                        return dict(kind="failure_geometry", **geometry_replay(index, baseline[index], protocol,
                            data, manifest, vehicle, models, head, budget))
                    row = continuation.replay_task(index, data, manifest, vehicle, models, head,
                                                  protocol, set(), budget, baseline[index])
                    return dict(kind="success_control", **row, exact_frozen_outcome=True)
                store.execute(f"task-{index}", evaluate)
        finally:
            budget.save()
        manifests = {i: paired.read(output / "units" / f"task-{i}" / "completed.json")
                     for i in chosen}
        measured_fail = [m["elapsed_seconds"] for i, m in manifests.items() if i in plan["failure_indices"]]
        measured_control = [m["elapsed_seconds"] for i, m in manifests.items() if i in plan["control_indices"]]
        estimate = 1.5 * (max(measured_fail) * len(plan["failure_indices"]) +
                          max(measured_control) * len(plan["control_indices"]))
        atomic_write_json(output / "preflight.json", dict(status="passed", sampled_indices=list(manifests),
            projected_total_seconds=estimate, measured_seconds=budget.elapsed(),
            uncertainty="按已测最慢失败/成功分别外推并乘1.5；不含长任务授权"))
        if preflight:
            print(dict(preflight="passed", projected_total_seconds=estimate, total_cases=len(plan["indices"])))
        else:
            audit(output)


def audit(output):
    plan, baseline = prepare(output)
    verify_hashes(plan["hashes"])
    rows = []
    for index in plan["indices"]:
        restored = verify_unit(output / "units" / f"task-{index}")
        if restored is None:
            raise ValueError(f"新回放缺少完成单元：{index}")
        row = restored[0]
        if row["index"] != index:
            raise ValueError("新回放索引错误")
        if index in plan["control_indices"] and not row["success"]:
            raise ValueError(f"原成功回退：{index}")
        rows.append(row)
    evidence = paired.read(output / "archive-attribution.json")
    tasks = {r["index"]: r for r in evidence["tasks"]}
    for row in rows:
        if row["index"] in tasks:
            task = tasks[row["index"]]
            if task["geometry_signature"] not in (None, row["collision_signature"]):
                raise ValueError("新旧几何诊断不一致")
            task.update(geometry_signature=row["collision_signature"],
                        first_mpc_risk_step=row["first_risk"],
                        persistent_mpc_risk_step=row["persistent_risk"],
                        geometry_replay_matched=True)
    report = dict(status="completed", task="T-211725", baseline=dict(success=282, collision=18, count=300),
        protected_success_count=len(plan["protected_success_indices"]),
        replayed_failures=len(tasks), replayed_success_controls=len(plan["control_indices"]),
        reused_evidence=evidence, tasks=list(tasks.values()),
        geometry_signatures=dict(Counter(t["geometry_signature"] for t in tasks.values())),
        recoverable_in_sample=[i for i, t in tasks.items() if t["recoverable_in_sample"]],
        no_success_in_sample=[i for i, t in tasks.items() if not t["recoverable_in_sample"]],
        limits=["复用完整候选分支，新执行冻结策略几何及成功回放",
                "接触几何签名不是充分因果；无见证不代表全局无解",
                "只冻结282项成功保护集合，新执行成功面板不等同282项全量重跑",
                "未训练、未修改策略，未产生新的总体到达率"])
    atomic_write_json(output / "report.json", report)
    lines = ["# 冻结方案S4/S8逐例归因", "", "状态：诊断完成，未修改在线算法。", "",
             f"新回放13个失败与{len(plan['control_indices'])}个原成功；全282原成功身份已冻结。", "",
             "| 索引 | 场景 | 接触几何签名 | 已采样完整分支 | 最早已验证采样步 |", "|---|---|---|---:|---:|"]
    for task in tasks.values():
        lines.append(f"| {task['index']} | {task['scene']} | {task['geometry_signature']} | "
                     f"{task['checked_branches']} | {task['earliest_verified_sample_step']} |")
    lines += ["", "首个时点不是全局最早可恢复时点；无成功分支不是物理无解。",
              "逐候选分数、切换门槛障碍、成功见证及全部限制见report.json。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({k: report[k] for k in ("status", "replayed_failures", "replayed_success_controls",
                                 "geometry_signatures", "recoverable_in_sample", "no_success_in_sample")})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("prepare", "preflight", "run", "audit"), default="prepare")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        prepared, _ = prepare(args.output)
        print(dict(prepared=True, failures=len(prepared["failure_indices"]), controls=len(prepared["control_indices"])))
    elif args.mode == "audit":
        audit(args.output)
    else:
        if args.mode == "run":
            preflight = paired.read(args.output / "preflight.json")
            if preflight["projected_total_seconds"] >= 3600:
                raise ValueError("预计小时级，须交付长任务计划由用户执行")
        run(args.output, preflight=args.mode == "preflight")
