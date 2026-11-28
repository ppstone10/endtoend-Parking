"""学生独立闭环及落盘重放：只加载一份学生，无在线教师或A*。"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from experiments import shared_planner_ablation as ablation
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from experiments.shared_planner_bank import engine_arguments
from experiments.shared_planner_execution import StudentSource, local_goal, student_candidates, trajectory_digest
from interfaces import ControlCmd, VehicleState
from model.shared_planner import load_shared_planner
from runtime import ClosedLoopEngine, NetworkSource
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


def public_row(row):
    return {key: value for key, value in row.items() if key not in {"states", "commands"}}


def evaluation_tasks(protocol):
    path = Path(protocol["data"])
    with np.load(path, allow_pickle=False) as archive:
        import json
        metadata = [json.loads(str(value)) for value in archive["task_meta"].tolist()]
        states = archive["states"]
    return metadata, states, load_dataset_manifest(path)


def summary(rows, baseline, *, paired, formal):
    indices = [row["meta"]["dataset_index"] for row in rows]
    outcomes = Counter(row["failure"] or "success" for row in rows)
    scene = defaultdict(lambda: dict(count=0, success=0, collision=0, margin_violation_episodes=0))
    for row in rows:
        group = scene[row["meta"]["scene_name"]]
        group["count"] += 1
        group["success"] += int(row["success"])
        group["collision"] += int(row["collision"])
        group["margin_violation_episodes"] += int(row["margin_steps"] > 0)
    count = len(rows)
    result = dict(count=count, outcomes=dict(outcomes), by_scene=dict(scene),
        success_rate=sum(row["success"] for row in rows) / count,
        collision_rate=sum(row["collision"] for row in rows) / count,
        margin_violation_episodes=sum(row["margin_steps"] > 0 for row in rows),
        planning_latency=ablation.latency([ms for row in rows for ms in row["selection_ms"]]),
        sensor_latency=ablation.latency([ms for row in rows for ms in row["sensor_ms"]]),
        network_latency=ablation.latency([ms for row in rows for ms in row["network_ms"]]),
        actual_mpc_latency=ablation.latency([ms for row in rows for ms in row["actual_mpc_ms"]]),
        selected_heads=dict(sum((Counter(row["head_counts"]) for row in rows), Counter())),
        paired_baseline_seed0=paired, formal=formal)
    result["execution_metrics"] = {name: dict(mean=float(np.mean([row[name] for row in rows])),
        p95=float(np.quantile([row[name] for row in rows], .95))) for name in (
            "final_pos_err", "final_yaw_err", "path_length_m", "parking_time_s", "tracking_rmse_m")}
    result["joint_target_met"] = bool(formal and count == 300 and result["success_rate"] > .7 and result["collision_rate"] < .1)
    result["dataset_scope"] = "development_300"
    result["target_scene_gates"] = {name: dict(count=group["count"], success_rate=group["success"] / group["count"],
        collision_rate=group["collision"] / group["count"], passed=group["success"] / group["count"] > .7
        and group["collision"] / group["count"] < .1) for name, group in scene.items() if name.startswith(("S4_", "S8_"))}
    result["all_targets_met"] = (result["joint_target_met"] and len(result["target_scene_gates"]) == 2
                                  and all(group["passed"] for group in result["target_scene_gates"].values()))
    if paired:
        from experiments.future_reference_study import compare_episodes
        result["comparison"] = compare_episodes([baseline[i] for i in indices], rows, indices)
        result["teacher_282_preserved"] = bool(formal and not result["comparison"]["lost"])
    return result


def run(output, checkpoint, *, indices=None, seed=0, seconds=10800, resume=False, preflight=False,
        model_loader=None, model_code_paths=()):
    frozen = ablation.paired.read(ablation.BASELINE / "plan.json")
    baseline = ablation.full.by_index(ablation.paired.read(ablation.BASELINE / "report.json")["episodes"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    provenance = payload.get("provenance", {})
    loader = load_shared_planner if model_loader is None else model_loader
    model = loader(checkpoint)
    if not preflight and not all(provenance.get(name) for name in (
            "coordinates_trained", "coordinate_gate_passed", "score_trained", "score_gate_passed")):
        raise ValueError("学生尚未通过坐标/评分内部筛选，正式学生测评拒绝未训练样机")
    chosen = ([34, 248] if preflight else list(range(300))) if indices is None else list(indices)
    if (not chosen or chosen != sorted(set(chosen)) or not set(chosen) <= set(range(300))
            or seed not in (0, 1, 2) or preflight and (len(chosen) > 2 or seconds > 180)):
        raise ValueError("索引/seed/短检预算不合法；短检最多2任务、180秒、每回合10控制步")
    expected_config = dict(frozen["protocol"]["model_config"], head_names=list(model.head_names))
    if model.model_config != expected_config:
        raise ValueError("学生输入/采样契约不符合原配对条件")
    protocol = dict(frozen["protocol"], checkpoint=str(Path(checkpoint).resolve()),
                    model_name="shared-neural-planner-v1", model_config=model.model_config,
                    control_seed=seed, max_steps=10 if preflight else 600)
    files = [Path(__file__), Path("experiments/shared_planner_execution.py"),
             Path("experiments/shared_planner_bank.py"), Path("model/shared_planner.py"),
             Path("experiments/shared_planner_labels.py"),
             Path("model/shared_decoder.py"),
             Path(ablation.__file__), Path(checkpoint), Path(protocol["data"]),
             Path(protocol["data"]).with_name("manifest.json"), ablation.BASELINE / "report.json",
             ablation.BASELINE / "plan.json"]
    if model_loader is not None:
        import inspect
        files.extend([Path(inspect.getfile(model_loader)), *map(Path,model_code_paths)])
    hashes = {name: digest for name, digest in frozen["hashes"].items() if Path(name).suffix == ".py"}
    hashes.update({str(path.resolve()): ablation.short.sha256(path) for path in files})
    for name, digest in hashes.items():
        if ablation.short.sha256(Path(name)) != digest:
            raise ValueError(f"学生评测冻结代码变化：{name}")
    plan = dict(schema="shared-planner-evaluation-v1", hashes=hashes, indices=chosen, protocol=protocol,
        checkpoint=str(Path(checkpoint).resolve()), seed=seed, preflight=preflight, seconds=seconds,
        formal=not preflight and chosen == list(range(300)), torch_version=str(torch.__version__),
        planner="student-internal-score-only", teacher_networks_loaded=0,
        model_parameters=sum(p.numel() for p in model.parameters()))
    if model_loader is not None:
        plan.update(schema="shared-planner-evaluation-v2",model_loader=f"{model_loader.__module__}.{model_loader.__name__}")
    metadata, starts, manifest = evaluation_tasks(protocol)
    if len(metadata) != 300 or len(starts) != 300:
        raise ValueError("原配对数据分母必须为300")
    vehicle = VehicleConfig(**manifest["vehicle_model"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        if (output / "plan.json").exists():
            if ablation.paired.read(output / "plan.json") != plan:
                raise ValueError("学生评测恢复身份不一致")
        else:
            atomic_write_json(output / "plan.json", plan)
        used = ablation.paired.read(output / "execution.json")["active_elapsed_seconds"] if resume else 0.
        budget = ablation.RunBudget(output, seconds, used)
        identities = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns) for name in hashes}

        def verify():
            if any((Path(name).stat().st_size, Path(name).stat().st_mtime_ns) != value
                   for name, value in identities.items()):
                raise ValueError("学生评测期间冻结身份变化")

        store = ExplorationStore(output, verify, budget)
        if resume and (output / "report.json").exists():
            completed = ablation.paired.read(output / "report.json")
            if completed.get("status") == "completed":
                if [row["meta"]["dataset_index"] for row in completed["episodes"]] != chosen:
                    raise ValueError("已完成学生报告分母不一致")
                for row in completed["episodes"]:
                    restored = verify_unit(output / "units" / f"task-{row['meta']['dataset_index']}")
                    if restored is None or public_row(restored[0]) != row:
                        raise ValueError("已完成学生单元与报告不一致")
                expected = summary(completed["episodes"], baseline, paired=seed == 0 and not preflight, formal=plan["formal"])
                if any(completed[key] != value for key, value in expected.items()):
                    raise ValueError("已完成学生指标汇总不一致")
                verify()
                print("SKIP VERIFIED completed student evaluation", output, flush=True)
                return completed

        def evaluate(index):
            task = reconstruct_dataset_task(metadata[index], root_seed=int(manifest["seed"]), vehicle=vehicle)
            _, pipeline = ablation.sensor_components(task.task, vehicle, model_config=model.model_config)
            args, margin = engine_arguments(task, vehicle)
            controller = ablation.ProfiledMPC(dt=.1, horizon=10, seed=seed + index, **vehicle.mpc_kwargs())
            source = StudentSource(pipeline, model, budget, controller, vehicle)
            start = VehicleState.from_array(starts[index])
            before = time.perf_counter()
            result = ClosedLoopEngine(mpc=controller, source=source, max_steps=protocol["max_steps"], **args).run(start, task.goal)
            wall_seconds = time.perf_counter() - before
            states = np.asarray([start.to_array(), *[state.to_array() for state in result.record.states]])
            commands = np.asarray([[cmd.v, cmd.omega] for cmd in result.record.cmds]).reshape(-1, 2)
            margin_steps = int(not margin.pose_free(*states[0, :3])) + sum(
                not margin.swept_segment_free(a[:3], b[:3]) for a, b in zip(states[:-1], states[1:]))
            for query in source.decisions:
                if query["step"] < len(result.record.plans):
                    query["executed_reference_sha256"] = trajectory_digest(result.record.plans[query["step"]])
                    if query["executed_reference_sha256"] != query["global_sha256"]:
                        raise ValueError("实际执行参考不等于学生原样选择的神经轨迹")
            return dict(meta=baseline[index]["meta"], success=bool(result.success), collision=bool(result.collision),
                failure=result.failure, steps=result.steps, final_pos_err=result.final_pos_err,
                final_yaw_err=result.final_yaw_err, margin_steps=int(margin_steps), states=states, commands=commands,
                decisions=source.decisions, head_counts=dict(source.counts), selection_ms=source.call_ms,
                sensor_ms=source.sensor_ms, network_ms=source.network_ms,
                path_length_m=float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()),
                parking_time_s=result.parking_time, tracking_rmse_m=result.tracking_rms,
                actual_mpc_ms=controller.actual_compute_ms, mpc_search=dict(controller.search_counts),
                wall_seconds=wall_seconds)

        rows = []
        try:
            for index in chosen:
                row, _ = store.execute(f"task-{index}", lambda _, i=index: evaluate(i))
                rows.append(public_row(row))
                atomic_write_json(output / "progress.json", dict(completed=len(rows), count=len(chosen),
                    success=sum(r["success"] for r in rows), collision=sum(r["collision"] for r in rows)))
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", error=str(exc), episodes=rows))
            budget.save()
            raise
        result = summary(rows, baseline, paired=seed == 0 and not preflight, formal=plan["formal"])
        result.update(status="completed", episodes=rows, elapsed_seconds=budget.elapsed())
        atomic_write_json(output / "report.json", result)
        budget.save()
    print({key: value for key, value in result.items() if key != "episodes"}, flush=True)
    return result


def audit(output, *, seconds=10800, resume=False, model_loader=None):
    output = Path(output)
    plan, report = ablation.paired.read(output / "plan.json"), ablation.paired.read(output / "report.json")
    expected_schema = "shared-planner-evaluation-v1" if model_loader is None else "shared-planner-evaluation-v2"
    if report["status"] != "completed" or plan["schema"] != expected_schema:
        raise ValueError("需要完整学生执行归档")
    if plan["torch_version"] != str(torch.__version__):
        raise ValueError("PyTorch版本变化，不能声称精确重放")
    for name, digest in plan["hashes"].items():
        if ablation.short.sha256(Path(name)) != digest:
            raise ValueError(f"学生归档输入发生变化：{name}")
    rows = ablation.full.by_index(report["episodes"])
    if list(rows) != plan["indices"] or len(list((output / "units").glob("task-*/completed.json"))) != len(rows):
        raise ValueError("学生完成单元或任务分母错误")
    loader = load_shared_planner if model_loader is None else model_loader
    expected_loader = None if model_loader is None else f"{model_loader.__module__}.{model_loader.__name__}"
    if plan.get("model_loader") != expected_loader:
        raise ValueError("评测审核模型加载器身份不同")
    model = loader(plan["checkpoint"])
    metadata, starts, manifest = evaluation_tasks(plan["protocol"])
    vehicle = VehicleConfig(**manifest["vehicle_model"])
    dynamics = DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    audit_root = output / "audit"
    audit_root.mkdir(exist_ok=True)
    audit_plan = dict(evaluation_plan_sha256=ablation.short.sha256(output / "plan.json"),
                     report_sha256=ablation.short.sha256(output / "report.json"), seconds=seconds)
    with exploration_lock(audit_root):
        if (audit_root / "plan.json").exists():
            if ablation.paired.read(audit_root / "plan.json") != audit_plan or not resume:
                raise ValueError("审计已存在，需同一身份显式--resume")
        else:
            atomic_write_json(audit_root / "plan.json", audit_plan)
        used = ablation.paired.read(audit_root / "execution.json")["active_elapsed_seconds"] if resume else 0.
        budget = ablation.RunBudget(audit_root, seconds, used)
        identity = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns) for name in plan["hashes"]}

        def verify():
            if (ablation.short.sha256(output / "plan.json") != audit_plan["evaluation_plan_sha256"]
                    or ablation.short.sha256(output / "report.json") != audit_plan["report_sha256"]
                    or any((Path(name).stat().st_size, Path(name).stat().st_mtime_ns) != value
                           for name, value in identity.items())):
                raise ValueError("学生审计期间冻结输入/报告变化")

        store = ExplorationStore(audit_root, verify, budget)

        def review(index):
            restored = verify_unit(output / "units" / f"task-{index}")
            if restored is None or public_row(restored[0]) != rows[index]:
                raise ValueError("学生原始单元摘要或报告不一致")
            row = restored[0]
            task = reconstruct_dataset_task(metadata[index], root_seed=int(manifest["seed"]), vehicle=vehicle)
            args, margin = engine_arguments(task, vehicle)
            states, commands = row["states"], row["commands"]
            if len(states) != len(commands) + 1 or len(commands) != row["steps"]:
                raise ValueError("学生状态/控制转移分母错误")
            np.testing.assert_array_equal(states[0], starts[index])
            hits, margin_steps = 0, int(not margin.pose_free(*states[0, :3]))
            for a, b, command in zip(states[:-1], states[1:], commands, strict=True):
                budget.check()
                np.testing.assert_allclose(dynamics.step(VehicleState.from_array(a), ControlCmd(*command), .1).to_array(), b,
                                           atol=1e-10, rtol=0)
                hits += not args["collision_checker"].swept_segment_free(a[:3], b[:3])
                margin_steps += not margin.swept_segment_free(a[:3], b[:3])
            arrived = bool(not hits and args["terminal"].reached(VehicleState.from_array(states[-1]), task.goal))
            if bool(hits) != row["collision"] or arrived != row["success"] or margin_steps != row["margin_steps"]:
                raise ValueError("学生动力学/碰撞/净空/到达独立判分不一致")
            expected_length = float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum())
            if abs(row["path_length_m"] - expected_length) > 1e-9 or abs(row["parking_time_s"] - .1 * row["steps"]) > 1e-9:
                raise ValueError("学生路径长度/仿真泊车时间不一致")
            _, pipeline = ablation.sensor_components(task.task, vehicle, model_config=model.model_config)
            pipeline.set_target_goals([task.goal])
            if [query["step"] for query in row["decisions"]] != list(range(0, row["steps"], 10)):
                raise ValueError("学生重规划相位或查询分母错误")
            tracking_squared = []
            for query_index, query in enumerate(row["decisions"]):
                budget.check()
                state = VehicleState.from_array(states[query["step"]])
                bev = pipeline.capture_bev(state.x, state.y, state.yaw)
                paths, chosen, utility = student_candidates(model, bev, local_goal(state, task.goal), state)
                global_points = NetworkSource._to_global(paths[chosen].points, state)
                if (chosen != query["selected"] or utility.tolist() != query["utility"]
                        or trajectory_digest(paths[chosen].points) != query["local_sha256"]
                        or trajectory_digest(global_points) != query["global_sha256"]
                        or query.get("executed_reference_sha256") != query["global_sha256"]):
                    raise ValueError("学生BEV重建/内部选头/实际执行参考重放不一致")
                end = row["decisions"][query_index + 1]["step"] if query_index + 1 < len(row["decisions"]) else row["steps"]
                positions = states[query["step"] + 1:end + 1, :2]
                distances = np.linalg.norm(positions[:, None] - global_points[None, :, :2], axis=-1).min(axis=1)
                tracking_squared.extend((distances ** 2).tolist())
            tracking_rmse = float(np.sqrt(np.mean(tracking_squared))) if tracking_squared else 0.
            if abs(tracking_rmse - row["tracking_rmse_m"]) > 1e-8:
                raise ValueError("学生实际参考跟踪误差重放不一致")
            return dict(index=index, steps=row["steps"], queries=len(row["decisions"]),
                        physical_replay=True, sensor_network_replay=True)

        checked = []
        for index in plan["indices"]:
            result, _ = store.execute(f"task-{index}", lambda _, i=index: review(i))
            checked.append(result)
        budget.save()
    baseline = ablation.full.by_index(ablation.paired.read(ablation.BASELINE / "report.json")["episodes"])
    expected = summary(report["episodes"], baseline, paired=plan["seed"] == 0 and not plan["preflight"], formal=plan["formal"])
    if any(report[key] != value for key, value in expected.items()):
        raise ValueError("学生指标汇总与原始单元不一致")
    result = dict(status="verified", formal=plan["formal"], count=len(checked),
        actual_transitions=sum(row["steps"] for row in checked), sensor_network_queries=sum(row["queries"] for row in checked),
        joint_target_met=report["joint_target_met"], teacher_networks_loaded=0,
        all_targets_met=report["all_targets_met"],
        plan_sha256=audit_plan["evaluation_plan_sha256"], report_sha256=audit_plan["report_sha256"])
    atomic_write_json(output / "independent-review.json", result)
    print(result, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "audit"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--seconds", type=float, default=10800)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "audit":
        audit(args.output, seconds=args.seconds, resume=args.resume)
    else:
        if args.checkpoint is None:
            parser.error("run需要--checkpoint")
        run(args.output, args.checkpoint, indices=args.indices, seed=args.seed,
            seconds=args.seconds, resume=args.resume, preflight=args.preflight)
