"""只由神经候选构造train父任务银行，并审计实际原MPC保持执行。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import shared_planner_ablation as ablation
from experiments.candidate_portfolio_study import TRAIN
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from experiments.portfolio_mpc_handoff import NominalPreviewMPC
from experiments.shared_planner_execution import (RecordingTeacherSource, StudentSource,
    held_execution, local_goal, student_candidates)
from experiments.shared_planner_labels import goal_prefix_label
from interfaces import BEVTensor, Trajectory, VehicleState
from model.shared_planner import load_shared_planner
from planner import RectangleFootprintCollisionChecker
from runtime import ClosedLoopEngine, NetworkSource, TerminalChecker
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json
from training.shared_planner_data import (BANK_SCHEMA, coverage, parent_partition,
                                         trajectory_fingerprint, validate_sample)


def read_training_tasks():
    # 不读取旧专家轨迹或数GB BEV，输入只来自现场传感器重建。
    with np.load(TRAIN, allow_pickle=False) as archive:
        metadata = [json.loads(str(value)) for value in archive["task_meta"].tolist()]
        states = archive["states"]
    return metadata, states, load_dataset_manifest(TRAIN)


def training_panel(metadata, per_scene):
    if not 1 <= per_scene <= 64:
        raise ValueError("每场景任务数限定1..64")
    scenes = defaultdict(list)
    for index, row in enumerate(metadata):
        if "recovery" not in row:
            scenes[row["scene_name"]].append(index)
    selected = []
    holdout_count = max(2, round(per_scene * .2)) if per_scene >= 4 else per_scene // 2
    partition_counts = {"fit": per_scene - holdout_count, "holdout": holdout_count}
    for scene, indices in sorted(scenes.items()):
        ranked = sorted(indices, key=lambda i: hashlib.sha256(
            ("shared-bank-v1|" + metadata[i]["task_id"]).encode()).hexdigest())
        # 父任务分组先固定，再在每场景的两组内独立确定性抽样。
        # 全场景直接取前N会让S8仅1个留出父任务，永远过不了至少2个的门槛。
        for partition, count in partition_counts.items():
            candidates = [i for i in ranked if parent_partition(metadata[i]["task_id"]) == partition]
            if len(candidates) < count:
                raise ValueError(f"{scene}/{partition}原始训练父任务不足{count}")
            selected.extend(candidates[:count])
    return sorted(selected)


def describe_training_panel(per_scene):
    metadata, _, _ = read_training_tasks()
    indices = training_panel(metadata, per_scene)
    groups = defaultdict(lambda: {"fit": 0, "holdout": 0})
    for index in indices:
        row = metadata[index]
        groups[row["scene_name"]][parent_partition(row["task_id"])] += 1
    return dict(parent_count=len(indices), indices=indices, by_scene=dict(groups))


def selected_names(selection):
    review = ablation.pruning_review(Path(selection))
    return tuple(review["approved_arm_names"])


def protocol_and_forbidden():
    frozen = ablation.paired.read(ablation.BASELINE / "plan.json")
    report = ablation.paired.read(ablation.BASELINE / "report.json")
    return frozen["protocol"], sorted({row["meta"]["task_id"] for row in report["episodes"]})


def engine_arguments(task, vehicle):
    env = task.task.scene.env
    checkers = [RectangleFootprintCollisionChecker(env, vehicle_length=vehicle.length,
        vehicle_width=vehicle.width, collision_margin=margin, resolution=vehicle.collision_check_resolution)
        for margin in (0., .2)]
    return dict(vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
                terminal=TerminalChecker(task.tol_pos, task.tol_yaw), env=env,
                collision_checker=checkers[0], replan_every=10, **vehicle.collision_kwargs()), checkers[1]


def emitted_candidates(kind, context, models, student, goal):
    target = local_goal(context.state, goal)
    if kind == "teacher":
        return [model.predict(context.bev, target, context.state) for model in models], None
    paths, _, _, cache = student_candidates(student, context.bev, target, context.state, with_cache=True)
    return paths, cache


def make_sample(context, paths, task, vehicle, args, margin_checker, budget, names, horizon, teacher_target):
    heads = len(paths)
    points = np.zeros((heads, horizon, 3), np.float32)
    mask = np.zeros((heads, horizon), np.float32)
    source_points, source_mask = points.copy(), mask.copy()
    evidence = []
    reference_safe, terminal_supported = [], []
    for i, path in enumerate(paths):
        budget.check()
        if path.dt != .2 or not 0 < path.horizon <= horizon or not np.isfinite(path.points).all():
            raise ValueError("候选采样/长度/数值与冻结契约不一致")
        source_points[i, :path.horizon] = path.points
        source_points[i, path.horizon:] = path.points[-1]
        source_mask[i, :path.horizon] = 1.
        if teacher_target == "goal_prefix":
            labeled = goal_prefix_label(path, context.state, task.goal, margin_checker, args["terminal"])
            if labeled is not None:
                path = labeled
        points[i, :path.horizon] = path.points
        points[i, path.horizon:] = path.points[-1]
        mask[i, :path.horizon] = 1.
        global_path = Trajectory(NetworkSource._to_global(path.points, context.state), path.dt)
        safe, _ = margin_checker.check_trajectory(context.state, global_path)
        endpoint = VehicleState(*global_path.points[-1])
        supported = args["terminal"].reached(endpoint, task.goal)
        outcome = held_execution(context, global_path, goal=task.goal, vehicle=vehicle,
            engine_kwargs=args, margin_checker=margin_checker, budget=budget, max_steps=600 - context.step)
        evidence.append(outcome)
        reference_safe.append(bool(safe))
        terminal_supported.append(bool(supported))
    outcomes = np.array([[row["success"], row["collision"]] for row in evidence], np.float32)
    margins = np.array([row["margin_steps"] for row in evidence], np.int64)
    eligible = ((outcomes[:, 0] == 1) & (outcomes[:, 1] == 0) & (margins == 0)
                & np.array(reference_safe) & np.array(terminal_supported))
    goal = local_goal(context.state, task.goal)
    return dict(sample_id=f"{task.task.task_id}|step-{context.step}", parent_id=task.task.task_id,
        partition=parent_partition(task.task.task_id), scene_name=task.task.scene_name, step=context.step,
        bev=context.bev.data.copy(), bev_metadata=context.bev.to_metadata(),
        goal=np.array([goal.x, goal.y, goal.yaw], np.float32),
        state=np.array([context.state.v, context.state.omega], np.float32),
        world_state=context.state.to_array(), world_goal=np.array([task.goal.x, task.goal.y, task.goal.yaw]),
        tol_pos=task.tol_pos, tol_yaw=task.tol_yaw, points=points, mask=mask,
        source_points=source_points, source_mask=source_mask, target_policy=teacher_target,
        outcomes=outcomes, eligible=eligible, margin_steps=margins,
        reference_safe=np.array(reference_safe), terminal_supported=np.array(terminal_supported), evidence=evidence)


def collect_task(index, metadata, starts, manifest, protocol, names, models, student, risk, vehicle, budget, kind, teacher_target):
    task = reconstruct_dataset_task(metadata[index], root_seed=int(manifest["seed"]), vehicle=vehicle)
    _, pipeline = ablation.sensor_components(task.task, vehicle, model_config=protocol["model_config"])
    controller = NominalPreviewMPC(dt=.1, horizon=10, seed=index, **vehicle.mpc_kwargs())
    if kind == "teacher":
        source = RecordingTeacherSource(pipeline, models, names, budget, controller, risk, vehicle)
    else:
        source = StudentSource(pipeline, student, budget, controller, vehicle, record=True)
    args, margin_checker = engine_arguments(task, vehicle)
    result = ClosedLoopEngine(mpc=controller, source=source, max_steps=600, **args).run(
        VehicleState.from_array(starts[index]), task.goal)
    if not source.contexts:
        raise ValueError("没有合法的神经访问查询，不能制造空银行")
    # 起步与沿程共最多2帧；所有同父任务帧绑定同一分组。
    selected = {0, len(source.contexts) // 2}
    samples = []
    for i, context in enumerate(source.contexts):
        if i not in selected:
            continue
        paths, cache = emitted_candidates(kind, context, models, student, task.goal)
        sample = make_sample(context, paths, task, vehicle, args, margin_checker, budget, names,
                             protocol["model_config"]["max_horizon"], teacher_target)
        if cache is not None:
            sample.update(cache)
        samples.append(sample)
    return dict(index=index, task_id=task.task.task_id, scene=task.task.scene_name,
                visitor_success=bool(result.success), samples=samples)


def collect(output, *, kind, selection=None, checkpoint=None, per_scene=16, indices=None, seconds=1800, resume=False, teacher_target="native"):
    if teacher_target not in {"native", "goal_prefix"} or (kind == "student" and teacher_target != "native"):
        raise ValueError("停止标签修正仅允许离线教师银行")
    protocol, forbidden = protocol_and_forbidden()
    metadata, starts, manifest = read_training_tasks()
    chosen = training_panel(metadata, per_scene) if indices is None else list(indices)
    if not chosen or chosen != sorted(set(chosen)) or any(not 0 <= i < len(metadata) for i in chosen):
        raise ValueError("训练索引必须为有序唯一非空合法集合")
    if any("recovery" in metadata[i] or metadata[i]["task_id"] in forbidden for i in chosen):
        raise ValueError("仅接纳独立原始训练父任务，拒绝恢复别名或评测任务")
    if kind == "teacher":
        if selection is None or checkpoint is not None:
            raise ValueError("teacher银行需要正式selection，不能指定学生")
        names = selected_names(selection)
        student = None
        _, models, _ = ablation.load_predictors(protocol, names)
        risk = ablation.short.load_head(ablation.full.HEAD)
        fingerprint = None
    else:
        if checkpoint is None or selection is not None:
            raise ValueError("student银行只加载坐标学生，不指定教师selection")
        student = load_shared_planner(checkpoint)
        payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
        if not payload["provenance"].get("coordinates_trained"):
            raise ValueError("不能给未训练结构样机生成正式评分银行")
        names, models, risk = student.head_names, None, None
        if {k: v for k, v in student.model_config.items() if k != "head_names"} != protocol["model_config"]:
            raise ValueError("学生输入/轨迹契约偏离冻结主模型")
        fingerprint = trajectory_fingerprint(student)
    frozen = ablation.paired.read(ablation.BASELINE / "plan.json")
    hashes = dict(frozen["hashes"])
    files = [TRAIN, TRAIN.with_name("manifest.json"), Path(__file__),
             Path("experiments/shared_planner_execution.py"), Path("training/shared_planner_data.py"),
             Path("model/shared_planner.py"), Path(ablation.__file__), ablation.BASELINE / "plan.json",
             ablation.BASELINE / "report.json", Path("model/shared_decoder.py"),
             Path("experiments/shared_planner_labels.py")]
    files.append(Path(selection) / "pruning-review.json" if kind == "teacher" else Path(checkpoint))
    hashes.update({str(path.resolve()): ablation.short.sha256(path) for path in files})
    for name, digest in hashes.items():
        if ablation.short.sha256(Path(name)) != digest:
            raise ValueError(f"银行输入SHA变化：{name}")
    plan = dict(schema=BANK_SCHEMA, kind=kind, teacher_target=teacher_target, scope="train", protocol=protocol,
                head_names=list(names), indices=chosen, parent_ids=[metadata[i]["task_id"] for i in chosen],
                forbidden_ids=forbidden, hashes=hashes, seconds=seconds,
                trajectory_fingerprint=fingerprint, selection=str(Path(selection).resolve()) if selection else None,
                checkpoint=str(Path(checkpoint).resolve()) if checkpoint else None,
                supervision="unaltered neural point values; explicit offline stop policy; actual MPC execution; strict .2m positives")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        if (output / "plan.json").exists():
            if ablation.paired.read(output / "plan.json") != plan:
                raise ValueError("银行恢复身份变化")
        else:
            atomic_write_json(output / "plan.json", plan)
        used = ablation.paired.read(output / "execution.json")["active_elapsed_seconds"] if resume else 0.
        budget = ablation.RunBudget(output, seconds, used)
        identities = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns) for name in hashes}

        def verify():
            if any((Path(name).stat().st_size, Path(name).stat().st_mtime_ns) != identity
                   for name, identity in identities.items()):
                raise ValueError("银行采集期间输入被改写")

        store = ExplorationStore(output, verify, budget)
        if resume and (output / "report.json").exists() and ablation.paired.read(output / "report.json")["status"] == "completed":
            bank_samples(output)
            verify()
            print("SKIP VERIFIED completed bank", output, flush=True)
            return ablation.paired.read(output / "report.json")
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        rows = []
        try:
            for index in chosen:
                row, _ = store.execute(f"task-{index}", lambda _, i=index: collect_task(
                    i, metadata, starts, manifest, protocol, names, models, student, risk, vehicle, budget, kind, teacher_target))
                rows.append(row)
                for sample in row["samples"]:
                    validate_sample(sample, head_names=names, max_horizon=protocol["model_config"]["max_horizon"],
                                    forbidden_ids=forbidden, kind=kind, hidden_dim=protocol["model_config"]["hidden_dim"])
                atomic_write_json(output / "progress.json", dict(completed=len(rows), count=len(chosen),
                    coverage=coverage([sample for row in rows for sample in row["samples"]], names)))
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", error=str(exc), completed=len(rows)))
            budget.save()
            raise
        samples = [sample for row in rows for sample in row["samples"]]
        atomic_write_json(output / "report.json", dict(status="completed", schema=BANK_SCHEMA,
            kind=kind, scope="train", parent_count=len(rows), sample_ids=[sample["sample_id"] for sample in samples],
            coverage=coverage(samples, names), elapsed_seconds=budget.elapsed()))
        budget.save()


def bank_samples(output):
    output = Path(output)
    plan = ablation.paired.read(output / "plan.json")
    report = ablation.paired.read(output / "report.json")
    if plan["schema"] != BANK_SCHEMA or plan["scope"] != "train" or report["status"] != "completed":
        raise ValueError("需要完整的train神经执行银行")
    if len(list((output / "units").glob("task-*/completed.json"))) != len(plan["indices"]):
        raise ValueError("银行完成单元分母错误")
    samples = []
    for index, parent_id in zip(plan["indices"], plan["parent_ids"], strict=True):
        verified = verify_unit(output / "units" / f"task-{index}")
        if verified is None or verified[0]["task_id"] != parent_id:
            raise ValueError("银行单元缺失或父任务身份错误")
        samples.extend(verified[0]["samples"])
    ids = [sample["sample_id"] for sample in samples]
    if len(set(ids)) != len(ids) or ids != report["sample_ids"]:
        raise ValueError("银行查询ID重复或报告不一致")
    for sample in samples:
        if sample["target_policy"] != plan["teacher_target"]:
            raise ValueError("银行停止标签策略漂移")
        validate_sample(sample, head_names=plan["head_names"], max_horizon=plan["protocol"]["model_config"]["max_horizon"],
                        forbidden_ids=plan["forbidden_ids"], kind=plan["kind"],
                        hidden_dim=plan["protocol"]["model_config"]["hidden_dim"])
    if report["coverage"] != coverage(samples, plan["head_names"]):
        raise ValueError("银行覆盖汇总不一致")
    return plan, samples


def audit(output):
    """从落盘控制/状态独立重放动力学、接触、完整车体余量和停止支撑。"""
    output = Path(output)
    plan, samples = bank_samples(output)
    for name, digest in plan["hashes"].items():
        if ablation.short.sha256(Path(name)) != digest:
            raise ValueError(f"银行冻结输入变化：{name}")
    metadata, _, manifest = read_training_tasks()
    indices = dict(zip(plan["parent_ids"], plan["indices"], strict=True))
    vehicle = VehicleConfig(**manifest["vehicle_model"])
    dynamics = DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    student = load_shared_planner(plan["checkpoint"]) if plan["kind"] == "student" else None
    models = ablation.load_predictors(plan["protocol"], plan["head_names"])[1] if student is None else None
    from interfaces import ControlCmd
    for sample in samples:
        if (output / "STOP").exists():
            raise RuntimeError("收到STOP，保留采集单元；审核尚未完成")
        task = reconstruct_dataset_task(metadata[indices[sample["parent_id"]]], root_seed=int(manifest["seed"]), vehicle=vehicle)
        args, margin = engine_arguments(task, vehicle)
        start = VehicleState.from_array(sample["world_state"])
        expected_goal = local_goal(start, task.goal)
        np.testing.assert_allclose(sample["goal"], [expected_goal.x, expected_goal.y, expected_goal.yaw], atol=1e-6, rtol=0)
        meta = sample["bev_metadata"]
        bev = BEVTensor(sample["bev"], meta["resolution"], tuple(meta["extent"]), meta["channels"], meta["camera_projection"])
        if student is not None:
            _, _, _, cache = student_candidates(student, bev, expected_goal, start, with_cache=True)
            for name, values in cache.items():
                np.testing.assert_array_equal(values, sample[name])
        else:
            for i, model in enumerate(models):
                raw = model.predict(bev, expected_goal, start)
                if raw.horizon != int(sample["source_mask"][i].sum()):
                    raise ValueError("教师原生停止点重放不一致")
                np.testing.assert_array_equal(raw.points, sample["source_points"][i, :raw.horizon])
                labeled = goal_prefix_label(raw, start, task.goal, margin, args["terminal"]) if plan["teacher_target"] == "goal_prefix" else None
                target = raw if labeled is None else labeled
                if target.horizon != int(sample["mask"][i].sum()):
                    raise ValueError("离线停止标签重放不一致")
                np.testing.assert_array_equal(target.points, sample["points"][i, :target.horizon])
        for i, evidence in enumerate(sample["evidence"]):
            count = int(sample["mask"][i].sum())
            path = Trajectory(NetworkSource._to_global(sample["points"][i, :count], start), .2)
            ref_safe = margin.check_trajectory(start, path)[0]
            supported = args["terminal"].reached(VehicleState(*path.points[-1]), task.goal)
            states, commands = evidence["states"], evidence["commands"]
            if len(states) != len(commands) + 1 or len(commands) != evidence["steps"]:
                raise ValueError("执行记录转移分母不一致")
            np.testing.assert_array_equal(states[0], start.to_array())
            hits = 0
            margin_steps = int(not margin.pose_free(*states[0, :3]))
            for a, b, command in zip(states[:-1], states[1:], commands, strict=True):
                actual = dynamics.step(VehicleState.from_array(a), ControlCmd(*command), .1).to_array()
                np.testing.assert_allclose(actual, b, atol=1e-10, rtol=0)
                hits += not args["collision_checker"].swept_segment_free(a[:3], b[:3])
                margin_steps += not margin.swept_segment_free(a[:3], b[:3])
            arrived = bool(not hits and args["terminal"].reached(VehicleState.from_array(states[-1]), task.goal))
            if (ref_safe != bool(sample["reference_safe"][i]) or supported != bool(sample["terminal_supported"][i])
                    or margin_steps != evidence["margin_steps"] or margin_steps != sample["margin_steps"][i]
                    or bool(hits) != evidence["collision"] or arrived != evidence["success"]
                    or list(sample["outcomes"][i]) != [int(arrived), int(bool(hits))]):
                raise ValueError("执行后独立几何/到达审计不一致")
    result = dict(status="verified", schema=BANK_SCHEMA, kind=plan["kind"], samples=len(samples),
        parents=len(plan["parent_ids"]), coverage=coverage(samples, plan["head_names"]),
        plan_sha256=ablation.short.sha256(output / "plan.json"), report_sha256=ablation.short.sha256(output / "report.json"),
        unit_completion_sha256={f"task-{index}": ablation.short.sha256(output / "units" / f"task-{index}" / "completed.json")
                                for index in plan["indices"]})
    atomic_write_json(output / "independent-review.json", result)
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("panel", "collect", "audit"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--kind", choices=("teacher", "student"), default="teacher")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--per-scene", type=int, default=16)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--teacher-target", choices=("native", "goal_prefix"), default="native")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "panel":
        print(json.dumps(describe_training_panel(args.per_scene), sort_keys=True), flush=True)
        return
    if args.output is None:
        parser.error("collect/audit需要--output")
    if args.action == "audit":
        audit(args.output)
    else:
        collect(args.output, kind=args.kind, selection=args.selection, checkpoint=args.checkpoint,
                per_scene=args.per_scene, indices=args.indices, seconds=args.seconds, resume=args.resume,
                teacher_target=args.teacher_target)


if __name__ == "__main__":
    main()
