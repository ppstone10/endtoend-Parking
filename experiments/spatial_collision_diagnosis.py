"""冻结网络的有界单变量碰撞诊断；不注册到训练或默认部署路径。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from experiments import closed_loop_evaluation as evaluation
from experiments.cem_polishing import CEMPolishedMPC
from experiments.component_capture import VerificationBudget
from experiments.reference_event_probe import rollout_controls
from interfaces import Trajectory
from scripts.diagnose_reference_execution import classify_contact, window_risks
from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


ARMS = ("raw", "anchor_first", "population_320", "omega_cost_020")


def anchor_first_pose(trajectory, state):
    """仅替换时间零的位姿；不移动其他点或补造环境信息。"""
    points = np.array(trajectory.points, copy=True)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError("轨迹须为非空(N,3)")
    points[0] = (state.x, state.y, state.yaw)
    return Trajectory(points, dt=trajectory.dt)


def controller_overrides(arm):
    if arm not in ARMS:
        raise ValueError("未知诊断分支")
    return ({"population": 320} if arm == "population_320" else
            {"w_omega": 0.2} if arm == "omega_cost_020" else {})


def array_digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(str((value.shape, value.dtype.str)).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def validate_request(baseline, indices, seeds, arms, seconds):
    protocol = baseline.get("evaluation", {})
    if (baseline.get("status") != "completed" or protocol.get("safety_mode") != "none"
            or protocol.get("max_steps") != 600 or protocol.get("replan_every") != 10
            or protocol.get("control_seed") != 0):
        raise ValueError("只接受已完成的原生seed=0、600步、重规划10步基线")
    available = [row["meta"]["dataset_index"] for row in baseline["episodes"]]
    if (not indices or len(set(indices)) != len(indices) or len(indices) > 40
            or not set(indices) <= set(available)):
        raise ValueError("索引须唯一、非空、属于基线且不超过40")
    if (not seeds or len(set(seeds)) != len(seeds) or 0 not in seeds
            or not set(seeds) <= {0, 1, 2}):
        raise ValueError("控制seed限0/1/2且必须包括0")
    if (not arms or len(set(arms)) != len(arms) or arms[0] != "raw"
            or not set(arms) <= set(ARMS)):
        raise ValueError("分支须唯一且以raw开始")
    if not 0 < seconds <= 1800 or len(indices) * len(seeds) * len(arms) > 240:
        raise ValueError("超出有界诊断预算")


def matches_baseline(result, expected):
    return (all(getattr(result, key) == expected[key]
                for key in ("success", "collision", "failure", "steps"))
            and all(np.isclose(getattr(result, key), expected[key], rtol=0, atol=1e-8)
                    for key in ("final_pos_err", "final_yaw_err")))


def summarize_pairs(rows, arms, seeds):
    summaries = []
    for seed in seeds:
        original = {r["index"]: r for r in rows if r["arm"] == "raw" and r["seed"] == seed}
        for arm in arms:
            selected = [r for r in rows if r["arm"] == arm and r["seed"] == seed]
            summaries.append(dict(
                arm=arm, seed=seed, count=len(selected),
                success=sum(r["success"] for r in selected),
                collision=sum(r["collision"] for r in selected),
                other_failure=sum(not r["success"] and not r["collision"] for r in selected),
                gained=[r["index"] for r in selected if r["success"] and not original[r["index"]]["success"]],
                lost=[r["index"] for r in selected if not r["success"] and original[r["index"]]["success"]],
            ))
    return summaries


def audit_control_sequence(mpc, controls, window, state, checker):
    predicted = rollout_controls(state, controls, mpc.dt)
    free = True
    previous = state.to_array()[:3]
    for point in predicted:
        free = free and checker.swept_segment_free(previous, point)
        previous = point
    return dict(cost=float(mpc._batch_cost(controls[None, :], window, state)[0]),
                physical_swept_free=bool(free), first_command=controls[:2].tolist())


def audit_frozen_context(mpc, controls, window, state, checker, step):
    """原上下文事后对照；精修/去角速度均不执行、不改变原回合。"""
    polished = CEMPolishedMPC.from_controller(mpc, max_evaluations=40)
    alternative = polished.polish_controls(controls, window, state)
    zero_omega = controls.copy()
    zero_omega[1::2] = 0
    return dict(step=step, state=state.to_array().tolist(),
                original=audit_control_sequence(mpc, controls, window, state, checker),
                original_cost_polished=audit_control_sequence(mpc, alternative, window, state, checker),
                same_v_zero_omega=audit_control_sequence(mpc, zero_omega, window, state, checker),
                polish=polished.polish_audits[-1])


def run_diagnosis(baseline_path, preflight_path, output, *, indices, seeds, arms, seconds):
    baseline_path, preflight_path, output = map(Path, (baseline_path, preflight_path, output))
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    validate_request(baseline, indices, seeds, arms, seconds)
    root = Path(__file__).resolve().parents[1]
    for relative, expected in preflight["code_sha256"].items():
        if sha256(root / relative) != expected:
            raise ValueError("冻结核心代码改变：" + relative)
    for item in preflight["inputs"].values():
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("冻结输入改变：" + item["path"])
    protocol = baseline["evaluation"]
    data_path, checkpoint = Path(protocol["data"]), Path(protocol["checkpoint"])
    launch = json.loads(baseline_path.with_name("launch.json").read_text(encoding="utf-8"))
    checkpoint_key = checkpoint.relative_to(root).as_posix()
    checkpoint_digests = {key.replace("\\", "/"): value
                          for key, value in launch["checkpoint_sha256"].items()}
    expected_checkpoint = checkpoint_digests.get(checkpoint_key)
    if expected_checkpoint is None or sha256(checkpoint) != expected_checkpoint:
        raise ValueError("正式checkpoint身份不匹配")
    output.mkdir(parents=True, exist_ok=False)
    budget = VerificationBudget(seconds)
    expected = {row["meta"]["dataset_index"]: row for row in baseline["episodes"]}
    first_inputs, rows = {}, []
    report = dict(status="running", diagnostic_only=True, automatic_training=False,
                  automatic_deployment=False, budget_seconds=seconds, indices=indices,
                  seeds=seeds, arms=arms, protocol=protocol, rows=rows,
                  identity=dict(baseline_sha256=sha256(baseline_path),
                                checkpoint_sha256=sha256(checkpoint), data_sha256=sha256(data_path),
                                core_sha256=preflight["code_sha256"],
                                diagnostic_sha256=sha256(Path(__file__))))
    atomic_write_json(output / "report.json", report)
    base_engine = evaluation.ClosedLoopEngine
    started = time.perf_counter()

    def observed_engine(arm, seed):
        class ObservedEngine(base_engine):
            def run(self, start, goal):
                budget.check()
                if self.mpc.population != 80 or self.mpc.w_omega != 0.02:
                    raise ValueError("MPC基线参数漂移")
                for key, value in controller_overrides(arm).items():
                    setattr(self.mpc, key, value)
                index = self.meta["dataset_index"]
                frames, windows, controls, contexts = [], [], [], []
                first_bev = []
                source = self.source
                capture, predict, compute = (source.sensor_pipeline.capture_bev,
                                             source.next_trajectory, self.mpc.compute)

                def capture_bev(*args, **kwargs):
                    budget.check()
                    bev = capture(*args, **kwargs)
                    if not first_bev:
                        first_bev.append(bev.data.copy())
                    return bev

                def next_trajectory(state):
                    trajectory, elapsed = predict(state)
                    applied = anchor_first_pose(trajectory, state) if arm == "anchor_first" else trajectory
                    frames.append(dict(state=state.to_array().copy(), raw=trajectory.points.copy(),
                                       applied=applied.points.copy(), dt=applied.dt))
                    return applied, elapsed

                def compute_command(trajectory, state):
                    budget.check()
                    command = compute(trajectory, state)
                    window = self.mpc._reference_points(self.mpc._aligned_cache, self.mpc._progress_idx)
                    windows.append(window.copy())
                    controls.append(self.mpc._last_u.copy())
                    if arm == "raw" and seed == 0 and index in (292, 296) and len(windows) <= 5:
                        contexts.append((len(windows)-1, deepcopy(state), window.copy(),
                                         self.mpc._last_u.copy(), deepcopy(self.mpc)))
                    return command

                source.sensor_pipeline.capture_bev = capture_bev
                source.next_trajectory, self.mpc.compute = next_trajectory, compute_command
                try:
                    result = super().run(start, goal)
                finally:
                    source.sensor_pipeline.capture_bev = capture
                    source.next_trajectory, self.mpc.compute = predict, compute
                match = matches_baseline(result, expected[index]) if seed == 0 and arm == "raw" else None
                if match is False:
                    raise ValueError(f"任务{index}未复现正式基线")
                first = frames[0]
                identity = array_digest(first_bev[0], first["raw"], first["state"])
                if arm == "raw":
                    first_inputs[(seed, index)] = identity
                if identity != first_inputs[(seed, index)]:
                    raise ValueError("各臂初始感知/网络输出身份不相等")
                states = np.asarray([s.to_array() for s in result.record.states])
                commands = np.asarray([[c.v, c.omega] for c in result.record.cmds])
                applied = Trajectory(first["applied"], first["dt"])
                initial_safe, reason = self.collision_checker.check_trajectory(start, applied)
                last_before = start.to_array() if len(states) == 1 else states[-2]
                rollout = rollout_controls(
                    start.__class__.from_array(last_before), controls[-1], self.mpc.dt)
                risk = window_risks(last_before, windows[-1], states[-1], rollout, self.collision_checker)
                row = dict(arm=arm, seed=seed, index=index, task_id=self.meta["task_id"],
                           success=result.success, collision=result.collision, failure=result.failure,
                           steps=result.steps, final_pos_err=result.final_pos_err,
                           final_yaw_err=result.final_yaw_err, tracking_rms=result.tracking_rms,
                           baseline_match=match, initial_input_sha256=identity,
                           initial_reference_swept_free=bool(initial_safe), initial_reference_reason=reason,
                           final_window_risk=risk, final_window_class=classify_contact(risk),
                           max_abs_omega=float(np.max(np.abs(commands[:, 1]))),
                           mean_abs_delta_omega=float(np.mean(np.abs(np.diff(commands[:, 1])))) if len(commands)>1 else 0,
                           frozen_contexts=[audit_frozen_context(mpc, u, window, state,
                                                               self.collision_checker, step)
                                            for step, state, window, u, mpc in contexts])
                arrays = dict(initial_state=start.to_array(), states=states, commands=commands,
                              windows=np.asarray(windows), controls=np.asarray(controls), first_bev=first_bev[0])
                for ordinal, frame in enumerate(frames):
                    arrays[f"raw_{ordinal:03d}"] = frame["raw"]
                    arrays[f"applied_{ordinal:03d}"] = frame["applied"]
                np.savez_compressed(output / f"{arm}-seed{seed}-{index}.npz", **arrays)
                rows.append(row)
                report["elapsed_seconds"] = time.perf_counter()-started
                atomic_write_json(output / "report.json", report)
                print(json.dumps({key: row[key] for key in ("arm", "seed", "index", "success", "collision", "steps")}), flush=True)
                return result
        return ObservedEngine

    try:
        for seed in seeds:
            for arm in arms:
                budget.check()
                with patch.object(evaluation, "ClosedLoopEngine", observed_engine(arm, seed)), patch.object(
                        evaluation, "select_evaluation_indices", return_value=list(indices)):
                    evaluation.run_dataset_network_evaluation(
                        data_path, checkpoint, samples=len(indices), selection="head",
                        max_steps=600, replan_every=10, control_seed=seed, safety_mode="none")
        report.update(status="completed", summaries=summarize_pairs(rows, arms, seeds))
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter()-started
        atomic_write_json(output / "report.json", report)
    return report
