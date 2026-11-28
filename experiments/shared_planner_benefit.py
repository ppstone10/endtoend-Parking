"""冻结三臂完整滚动收益诊断；不晋级权重、不训练、不修改生产入口。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments import shared_planner_ablation as old
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from experiments.shared_planner_bank import engine_arguments
from experiments.shared_planner_evaluation import evaluation_tasks
from experiments.shared_planner_execution import StudentSource, local_goal, student_candidates, trajectory_digest
from interfaces import ControlCmd, Trajectory, VehicleState
from model.shared_planner import load_shared_planner
from model.shared_planner_scoring import load_scoring_planner
from runtime import ClosedLoopEngine, NetworkSource
from sim import DifferentialDriveModel, Maneuver, NoiseLevel, TaskSampler, TaskType, VehicleConfig
from training.reporting import atomic_write_json
from training.shared_planner_data import trajectory_fingerprint


SCHEMA = "shared-planner-benefit-v1"
ARMS = ("A", "B", "C")
NAMES = ("position", "reflection", "continued", "no_position")
COORDINATES = Path("runs/verification/shared-neural-student-stratified-20261123/coordinates/candidate.pt")
POLICY = Path("runs/verification/shared-score-factorial-20261123/prefix-rank/candidate.pt")
OLD_RESULT = Path("runs/verification/shared-neural-ablation-20261122/drop-position_short")
ROOT_SEED = 2026112301


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    return old.short.sha256(Path(path))


def benefit_gate(base, candidate):
    checks = dict(basic=candidate["success_rate"] > .7 and candidate["collision_rate"] < .1,
        arrival_preserved=candidate["success_rate"] >= base["success_rate"] - .02 - 1e-12,
        collision_not_increased=candidate["collision_rate"] <= base["collision_rate"] + 1e-12,
        mean_twenty_percent=candidate["episode_planning_mean_ms"] <= .8 * base["episode_planning_mean_ms"] + 1e-12,
        p95_twenty_percent=candidate["planning_p95_ms"] <= .8 * base["planning_p95_ms"] + 1e-12,
        deadline_not_worse=candidate["over_one_second_rate"] <= base["over_one_second_rate"] + 1e-12)
    return dict(checks=checks, passed=all(checks.values()))


def clustered_delta_interval(base, candidate, repeats=2000):
    """按布局聚类，同时重采样相同布局的所有控制seed，避免伪独立。"""
    def grouped(rows):
        groups = defaultdict(list)
        for row in rows:
            groups[row["parent_id"]].append([float(row["success"]), float(row["collision"])])
        return {k: np.asarray(v).mean(axis=0) for k, v in groups.items()}
    a, b = grouped(base), grouped(candidate)
    if set(a) != set(b) or not a:
        raise ValueError("聚类比较的父任务必须配对且非空")
    delta = np.asarray([b[k] - a[k] for k in sorted(a)])
    rng = np.random.default_rng(20261123)
    values = delta[rng.integers(len(delta), size=(repeats, len(delta)))].mean(axis=1)
    low, high = np.quantile(values, [.025, .975], axis=0)
    return dict(parents=len(delta), success_delta=float(delta[:, 0].mean()),
        collision_delta=float(delta[:, 1].mean()), success_delta_95=[float(low[0]), float(high[0])],
        collision_delta_95=[float(low[1]), float(high[1])], repeats=repeats)


def build_panel(protocol, per_scene=30):
    metadata, starts, manifest = evaluation_tasks(protocol)
    vehicle = VehicleConfig(**manifest["vehicle_model"])
    tasks = [dict(scope="development", index=i, metadata=m, start=starts[i].tolist(),
        root_seed=int(manifest["seed"])) for i, m in enumerate(metadata)]
    groups = defaultdict(list)
    for m in metadata:
        groups[m["scene_name"]].append(m)
    if len(groups) != 7:
        raise ValueError("历史数据应包含7场景")
    sampler = TaskSampler(seed=ROOT_SEED, vehicle_length=vehicle.length, vehicle_width=vehicle.width,
                          collision_margin=vehicle.collision_margin)
    fresh = []
    for scene, templates in sorted(groups.items()):
        ranked = sorted(templates, key=lambda m: hashlib.sha256(("benefit-template|" + m["task_id"]).encode()).hexdigest())
        for j in range(per_scene):
            template = ranked[j % len(ranked)]
            difficulty = template["difficulty"]
            index = 100000 + len(fresh)
            task = sampler.sample(scene, TaskType(template["task_type"]), index,
                maneuver=Maneuver(difficulty["maneuver"]), adjacent_occupancy=int(difficulty["adjacent_occupancy"]),
                noise_level=NoiseLevel(difficulty["noise_level"]))
            # 多目标任务固定选距离初态最近的目标；只使用题目给定候选，不做路径搜索。
            goal = task.goal if task.goal is not None else min(task.candidate_goals,
                key=lambda g: (np.hypot(g.x - task.start.x, g.y - task.start.y), g.spot_id))
            m = task.to_metadata()
            m["dataset"] = dict(vehicle_model=vehicle.to_metadata(), selected_goal=goal.to_metadata(),
                goal_policy="fixed-nearest-start-no-planner")
            fresh.append(dict(scope="fresh", index=len(fresh), metadata=m,
                start=task.start.to_array().tolist(), root_seed=ROOT_SEED, template_id=template["task_id"]))
    tasks.extend(fresh)
    ids = [t["metadata"]["task_id"] for t in tasks]
    blocked = set(ids[:300])
    bank = read("runs/verification/shared-neural-student-stratified-20261123/student-bank/plan.json")
    blocked.update(bank["parent_ids"])
    consumed = read("runs/verification/shared-neural-three-step-20261123/consumed-independent-cohort.json")
    blocked.update(consumed["parent_ids"])
    if len(ids) != len(set(ids)) or blocked.intersection(t["metadata"]["task_id"] for t in fresh):
        raise ValueError("新父任务与已有任务重复")
    for t in fresh:
        reconstruct_dataset_task(t["metadata"], root_seed=t["root_seed"], vehicle=vehicle)
    return tasks, manifest


class RecordedPortfolio(old.AblationSource):
    """保留原选轨全部语义，记录实际选择；B仅替换原生网络候选。"""
    def __init__(self, *args, shared=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared = shared
        self.decisions = []
        self.paths = None

    def _predict(self, model, name, bev, state):
        if self.shared is None:
            return super()._predict(model, name, bev, state)
        if self.paths is None:
            with old.timed(self.samples, "network/shared"):
                local_paths, _, _ = student_candidates(self.shared, bev, local_goal(state, self._goal), state)
                self.paths = {n: Trajectory(self._to_global(p.points, state), p.dt)
                              for n, p in zip(self.names, local_paths, strict=True)}
        return self.paths[name]

    def next_trajectory(self, state):
        self.paths = None
        before = self.counts.copy()
        path, elapsed = super().next_trajectory(state)
        chosen = next(name for name in self.counts if self.counts[name] > before[name])
        self.decisions.append(dict(step=self.mpc.search_counts.get("solves", 0), selected=chosen,
                                   global_sha256=trajectory_digest(path.points)))
        return path, elapsed


class Models:
    def __init__(self, protocol):
        self.parent, self.predictors, self.size = old.load_predictors(protocol, NAMES)
        self.head = old.short.load_head(old.full.HEAD)
        self.shared = load_scoring_planner(POLICY)
        coordinates = load_shared_planner(COORDINATES)
        if tuple(self.shared.head_names) != NAMES or trajectory_fingerprint(self.shared) != trajectory_fingerprint(coordinates):
            raise ValueError("B/C必须使用相同原生轨迹模型")
        self.shared_parameters = sum(p.numel() for p in self.shared.parameters())


def execute_episode(task_entry, arm, seed, models, vehicle, budget, max_steps):
    task = reconstruct_dataset_task(task_entry["metadata"], root_seed=task_entry["root_seed"], vehicle=vehicle)
    _, pipeline = old.sensor_components(task.task, vehicle, model_config=models.parent.model_config if hasattr(models.parent, "model_config") else
                                        {k: v for k, v in models.shared.model_config.items() if k != "head_names"})
    args, margin = engine_arguments(task, vehicle)
    controller = old.ProfiledMPC(dt=.1, horizon=10, seed=seed + task_entry["index"], **vehicle.mpc_kwargs())
    if arm == "C":
        source = StudentSource(pipeline, models.shared, budget, controller, vehicle)
    else:
        source = RecordedPortfolio(pipeline, models.predictors, NAMES, budget, controller, models.head, vehicle,
                                   shared=models.shared if arm == "B" else None)
    start = VehicleState.from_array(np.asarray(task_entry["start"]))
    result = ClosedLoopEngine(mpc=controller, source=source, max_steps=max_steps, **args).run(start, task.goal)
    states = np.asarray([start.to_array(), *[s.to_array() for s in result.record.states]])
    commands = np.asarray([[c.v, c.omega] for c in result.record.cmds]).reshape(-1, 2)
    violations = int(not margin.pose_free(*states[0, :3])) + sum(
        not margin.swept_segment_free(a[:3], b[:3]) for a, b in zip(states[:-1], states[1:]))
    decisions = source.decisions
    for query in decisions:
        if trajectory_digest(result.record.plans[query["step"]]) != query["global_sha256"]:
            raise ValueError("发出参考与实际执行参考不一致")
    if arm == "C":
        phases = dict(sensor_bev=source.sensor_ms, network=source.network_ms)
    else:
        phases = dict(source.samples)
    return dict(arm=arm, scope=task_entry["scope"], index=task_entry["index"], seed=seed,
        parent_id=task.task.task_id, scene=task.task.scene.name, success=bool(result.success), collision=bool(result.collision),
        failure=result.failure, steps=result.steps, final_pos_err=result.final_pos_err, final_yaw_err=result.final_yaw_err,
        path_length_m=float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum()),
        parking_time_s=result.parking_time, tracking_rmse_m=result.tracking_rms,
        margin_steps=int(violations), states=states, commands=commands, decisions=decisions,
        selected_heads=dict(source.counts), selection_ms=source.call_ms, phase_ms=phases,
        actual_mpc_ms=controller.actual_compute_ms, mpc_search=dict(controller.search_counts))


def public(row):
    return {k: v for k, v in row.items() if k not in {"states", "commands", "decisions"}}


def key_for(entry, seed, arm):
    return f"{entry['scope']}-{entry['index']}-seed{seed}-{arm.lower()}"


def schedule(plan):
    for t in plan["tasks"]:
        for seed in ([0] if t["scope"] == "development" else [0, 1, 2]):
            # 固定轮换各臂执行顺序，减小首臂/缓存/机器热态造成的计时偏差。
            offset = (t["index"] + seed) % 3
            for arm in ARMS[offset:] + ARMS[:offset]:
                yield t, seed, arm


def init(output, *, preflight=False, per_scene=30, seconds=43200):
    frozen, _, _ = old.checked_baseline()
    tasks, manifest = build_panel(frozen["protocol"], per_scene)
    if preflight:
        # 入口检查复用首个新布局，不作选型；最终另报排除此布局的209父任务敏感性结果。
        tasks = [t for t in tasks if t["scope"] == "development" and t["index"] in (34, 248)] + [t for t in tasks if t["scope"] == "fresh"][:1]
    models = Models(frozen["protocol"])
    # 验证全部已导入项目模块和原冻结依赖；不扫描不相关的历史源码。
    import sys
    root = Path.cwd().resolve()
    files = {Path(m.__file__).resolve() for m in tuple(sys.modules.values())
             if getattr(m, "__file__", None) and Path(m.__file__).suffix == ".py" and Path(m.__file__).is_file()
             and Path(m.__file__).resolve().is_relative_to(root)}
    files.update(Path(p) for p in frozen["hashes"])
    files.update([COORDINATES.resolve(), POLICY.resolve(), OLD_RESULT / "plan.json", OLD_RESULT / "report.json",
                  Path("spec/shared_planner_benefit.md"), Path("scripts/run_shared_planner_benefit.ps1")])
    hashes = {str(p.resolve()): digest(p) for p in files}
    plan = dict(schema=SCHEMA, protocol=frozen["protocol"], vehicle=manifest["vehicle_model"], tasks=tasks,
        hashes=hashes, torch_version=str(torch.__version__), device="cpu", threads=1, seconds=seconds,
        preflight=preflight, max_steps=10 if preflight else 600, diagnostic_only=True, training_repeats=1,
        root_seed=ROOT_SEED, per_scene=per_scene, coordinates=str(COORDINATES.resolve()), policy=str(POLICY.resolve()),
        model_size=dict(old=models.size, shared_parameters=models.shared_parameters),
        rules=dict(arrival_drop_max=.02, collision_increase_max=0, mean_reduction_min=.2,
                   p95_reduction_min=.2, basic_arrival_strict=.7, basic_collision_strict=.1))
    plan["episodes"] = sum(1 for _ in schedule(plan))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "plan.json", plan)
    snapshot = output / "source-snapshot"
    for name, sha in hashes.items():
        p = Path(name)
        if p.suffix == ".py" and p.is_relative_to(root):
            target = snapshot / p.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            data = p.read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("源码快照期间身份发生变化")
            target.write_bytes(data)
    print(json.dumps(dict(status="prepared", episodes=plan["episodes"], preflight=preflight,
                         model_size=plan["model_size"], frozen_files=len(hashes)), ensure_ascii=False), flush=True)
    return plan


def check_identity(output):
    plan = read(Path(output) / "plan.json")
    if plan["schema"] != SCHEMA or plan["torch_version"] != str(torch.__version__) or torch.get_num_threads() != 1:
        raise ValueError("schema/PyTorch/线程身份不同")
    for p, sha in plan["hashes"].items():
        if digest(p) != sha:
            raise ValueError(f"冻结输入发生变化：{p}")
    return plan


def run(output):
    output = Path(output)
    plan = check_identity(output)
    models, vehicle = Models(plan["protocol"]), VehicleConfig(**plan["vehicle"])
    identities = {p: (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in plan["hashes"]}
    def verify():
        if (output / "STOP").exists():
            raise RuntimeError("收到STOP，保留完成单元，不自动重启")
        if any((Path(p).stat().st_size, Path(p).stat().st_mtime_ns) != v for p, v in identities.items()):
            raise ValueError("运行期间冻结输入发生变化")
    used = read(output / "execution.json")["active_elapsed_seconds"] if (output / "execution.json").exists() else 0.
    budget = old.RunBudget(output, plan["seconds"], used)
    baseline = {r["meta"]["dataset_index"]: r for r in read(OLD_RESULT / "report.json")["episodes"]}
    rows = []
    with exploration_lock(output):
        store = ExplorationStore(output, verify, budget)
        if (output / "report.json").exists():
            completed = read(output / "report.json")
            if completed.get("status") == "completed":
                expected_keys = [key_for(t, s, a) for t, s, a in schedule(plan)]
                if len(completed["episodes"]) != len(expected_keys) or completed["plan_sha256"] != digest(output / "plan.json"):
                    raise ValueError("完成报告身份或分母错误")
                for key, expected in zip(expected_keys, completed["episodes"], strict=True):
                    restored = verify_unit(output / "units" / key)
                    if restored is None or public(restored[0]) != expected:
                        raise ValueError("完成报告与原始单元不同")
                verify()
                print("SKIP VERIFIED completed measurement", flush=True)
                return completed
        try:
            for entry, seed, arm in schedule(plan):
                row, _ = store.execute(key_for(entry, seed, arm), lambda _: execute_episode(
                    entry, arm, seed, models, vehicle, budget, plan["max_steps"]))
                if not plan["preflight"] and entry["scope"] == "development" and arm == "A":
                    ref = baseline[entry["index"]]
                    if any(row[k] != ref[k] for k in ("success", "collision", "failure", "steps", "final_pos_err", "final_yaw_err")):
                        raise ValueError(f"旧方案未精确复现归档：{entry['index']}")
                rows.append(public(row))
                atomic_write_json(output / "progress.json", dict(status="running", completed=len(rows), count=plan["episodes"],
                    latest=key_for(entry, seed, arm), by_arm={a: dict(count=sum(r["arm"] == a for r in rows),
                    success=sum(r["success"] for r in rows if r["arm"] == a), collision=sum(r["collision"] for r in rows if r["arm"] == a)) for a in ARMS}))
        except BaseException as exc:
            atomic_write_json(output / "interruption.json", dict(error=str(exc), completed=len(rows)))
            budget.save()
            raise
        if len(rows) != plan["episodes"]:
            raise ValueError("完整分母错误")
        report = dict(status="completed", diagnostic_only=True, count=len(rows), episodes=rows,
                      plan_sha256=digest(output / "plan.json"), elapsed_seconds=budget.elapsed())
        atomic_write_json(output / "report.json", report)
        budget.save()
    return report


def audit(output):
    output = Path(output)
    plan = check_identity(output)
    report = read(output / "report.json")
    if report["status"] != "completed" or report["count"] != plan["episodes"] or report["plan_sha256"] != digest(output / "plan.json"):
        raise ValueError("未完成或报告身份不同")
    audit_root = output / "audit"
    audit_root.mkdir(exist_ok=True)
    audit_identity = dict(plan_sha256=digest(output / "plan.json"), report_sha256=digest(output / "report.json"))
    if (audit_root / "plan.json").exists() and read(audit_root / "plan.json") != audit_identity:
        raise ValueError("审计来源发生变化")
    atomic_write_json(audit_root / "plan.json", audit_identity)
    budget = old.RunBudget(output, plan["seconds"], read(audit_root / "execution.json")["active_elapsed_seconds"] if (audit_root / "execution.json").exists() else 0.)
    # 预算产物归审计目录，STOP沿用根目录。
    budget.output = audit_root
    models, vehicle = Models(plan["protocol"]), VehicleConfig(**plan["vehicle"])
    dynamics = DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    identities = {p: (Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in plan["hashes"]}
    if len(list((output / "units").glob("*/completed.json"))) != plan["episodes"]:
        raise ValueError("原始完成单元数量错误")
    def verify():
        if (output / "STOP").exists():
            raise RuntimeError("审计收到STOP")
        if (digest(output / "report.json") != audit_identity["report_sha256"]
                or digest(output / "plan.json") != audit_identity["plan_sha256"]
                or any((Path(p).stat().st_size, Path(p).stat().st_mtime_ns) != v for p, v in identities.items())):
            raise ValueError("审计期间报告/计划/冻结来源变化")
    def review(entry, seed, arm, expected):
        key = key_for(entry, seed, arm)
        restored = verify_unit(output / "units" / key)
        if restored is None or public(restored[0]) != expected:
            raise ValueError(f"原始单元/报告不一致：{key}")
        row = restored[0]
        task = reconstruct_dataset_task(entry["metadata"], root_seed=entry["root_seed"], vehicle=vehicle)
        args, margin = engine_arguments(task, vehicle)
        states, commands = row["states"], row["commands"]
        np.testing.assert_array_equal(states[0], np.asarray(entry["start"]))
        if len(states) != len(commands) + 1 or len(commands) != row["steps"]:
            raise ValueError("动力学转移分母错误")
        hits, violations = 0, int(not margin.pose_free(*states[0, :3]))
        for a, b, cmd in zip(states[:-1], states[1:], commands, strict=True):
            budget.check()
            np.testing.assert_allclose(dynamics.step(VehicleState.from_array(a), ControlCmd(*cmd), .1).to_array(), b, rtol=0, atol=1e-10)
            hits += not args["collision_checker"].swept_segment_free(a[:3], b[:3])
            violations += not margin.swept_segment_free(a[:3], b[:3])
        arrived = not hits and args["terminal"].reached(VehicleState.from_array(states[-1]), task.goal)
        if bool(hits) != row["collision"] or bool(arrived) != row["success"] or violations != row["margin_steps"]:
            raise ValueError("独立几何判分不一致")
        replay = execute_episode(entry, arm, seed, models, vehicle, budget, plan["max_steps"])
        np.testing.assert_array_equal(replay["states"], states)
        np.testing.assert_array_equal(replay["commands"], commands)
        if replay["decisions"] != row["decisions"] or replay["selected_heads"] != row["selected_heads"]:
            raise ValueError("完整感知/网络/选轨重放不同")
        return dict(key=key, transitions=row["steps"], queries=len(row["decisions"]), verified=True,
                    completed_sha256=digest(output / "units" / key / "completed.json"))
    evidence = []
    with exploration_lock(audit_root):
        store = ExplorationStore(audit_root, verify, budget)
        for (entry, seed, arm), expected in zip(schedule(plan), report["episodes"], strict=True):
            row, _ = store.execute(key_for(entry, seed, arm), lambda _, e=entry, s=seed, a=arm, r=expected: review(e, s, a, r))
            evidence.append(row)
            atomic_write_json(audit_root / "progress.json", dict(completed=len(evidence), count=plan["episodes"]))
        result = dict(status="verified", count=len(evidence), **audit_identity,
                      transitions=sum(r["transitions"] for r in evidence), queries=sum(r["queries"] for r in evidence), units=evidence)
        atomic_write_json(output / "independent-review.json", result)
        budget.save()
    return result


def metrics(rows):
    calls = [x for r in rows for x in r["selection_ms"]]
    return dict(count=len(rows), success=sum(r["success"] for r in rows), collision=sum(r["collision"] for r in rows),
        outcomes=dict(Counter(r["failure"] or "success" for r in rows)), success_rate=float(np.mean([r["success"] for r in rows])),
        collision_rate=float(np.mean([r["collision"] for r in rows])),
        episode_planning_mean_ms=float(np.mean([np.mean(r["selection_ms"]) for r in rows])),
        planning_mean_ms=float(np.mean(calls)), planning_p95_ms=float(np.quantile(calls, .95)),
        planning_p99_ms=float(np.quantile(calls, .99)), over_one_second_rate=float(np.mean(np.asarray(calls) > 1000)),
        margin_violation_episodes=sum(r["margin_steps"] > 0 for r in rows),
        execution={k: float(np.mean([r[k] for r in rows])) for k in ("parking_time_s", "path_length_m", "tracking_rmse_m", "final_pos_err", "final_yaw_err")},
        actual_mpc_mean_ms=float(np.mean([x for r in rows for x in r["actual_mpc_ms"]])))


def summarize(output):
    output = Path(output)
    plan = check_identity(output)
    report, review = read(output / "report.json"), read(output / "independent-review.json")
    if review["status"] != "verified" or review["count"] != plan["episodes"] or review["report_sha256"] != digest(output / "report.json"):
        raise ValueError("需要完整独立审计")
    if plan["preflight"]:
        result = dict(status="preflight_verified", diagnostic_only=True, count=plan["episodes"], adoption_decision="not_applicable")
    else:
        rows = report["episodes"]
        panels = {}
        for scope, seeds in (("development", [0]), ("fresh", [0, 1, 2])):
            for seed in seeds:
                chosen = [r for r in rows if r["scope"] == scope and r["seed"] == seed]
                name = f"{scope}-seed{seed}"
                panels[name] = {a: metrics([r for r in chosen if r["arm"] == a]) for a in ARMS}
                panels[name]["gates"] = {}
                for a in ("B", "C"):
                    gate = benefit_gate(panels[name]["A"], panels[name][a])
                    scenes = {}
                    for scene in sorted({r["scene"] for r in chosen if r["scene"].startswith(("S4_", "S8_"))}):
                        base = metrics([r for r in chosen if r["arm"] == "A" and r["scene"] == scene])
                        new = metrics([r for r in chosen if r["arm"] == a and r["scene"] == scene])
                        checks = benefit_gate(base, new)["checks"]
                        scenes[scene] = dict(baseline=base, candidate=new, passed=all(checks[k] for k in
                            ("basic", "arrival_preserved", "collision_not_increased")))
                    gate["target_scenes"] = scenes
                    gate["passed"] = gate["passed"] and len(scenes) == 2 and all(s["passed"] for s in scenes.values())
                    panels[name]["gates"][a] = gate
        qualified = {a: all(p["gates"][a]["passed"] for p in panels.values()) for a in ("B", "C")}
        adopted = "retain_full_C" if qualified["C"] else "retain_shared_B_only" if qualified["B"] else "do_not_adopt_current_shared_version"
        fresh = [r for r in rows if r["scope"] == "fresh"]
        result = dict(status="reviewed", diagnostic_only=True, count=len(rows), panels=panels, qualified=qualified,
            adoption_decision=adopted, training_repeats=1, architecture_impossibility_claim=False,
            intervals={a: clustered_delta_interval([r for r in fresh if r["arm"] == "A"], [r for r in fresh if r["arm"] == a]) for a in ("B", "C")},
            by_scene={scope: {scene: {a: metrics([r for r in rows if r["scope"] == scope and r["scene"] == scene and r["arm"] == a]) for a in ARMS}
                for scene in sorted({r["scene"] for r in rows if r["scope"] == scope})} for scope in ("development", "fresh")},
            paired_changes={scope: {a: dict(lost=[dict(parent_id=b["parent_id"], seed=b["seed"]) for b, n in zip(
                [r for r in rows if r["scope"] == scope and r["arm"] == "A"], [r for r in rows if r["scope"] == scope and r["arm"] == a], strict=True) if b["success"] and not n["success"]])
                for a in ("B", "C")} for scope in ("development", "fresh")})
    atomic_write_json(output / "decision.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in {"panels", "by_scene", "paired_changes"}}, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "run", "audit", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--seconds", type=float, default=43200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "init":
        init(args.output, preflight=args.preflight, seconds=args.seconds)
    else:
        {"run": run, "audit": audit, "summarize": summarize}[args.action](args.output)


if __name__ == "__main__":
    main()
