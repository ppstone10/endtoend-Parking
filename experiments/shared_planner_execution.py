"""共享学生/离线银行的感知执行适配；不给轨迹加搜索或几何修补。"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import time
from unittest.mock import patch

import numpy as np
import torch

from experiments.shared_planner_ablation import AblationSource
from experiments.portfolio_risk_features import occupied_in_world
from experiments.recovery_execution import MarginAuditEngine
from interfaces import GoalPose, Trajectory
from runtime import NetworkSource


@dataclass
class NeuralContext:
    step: int
    state: object
    mpc: object
    pipeline: object
    bev: object


def local_goal(state, goal):
    source = NetworkSource(None, None)
    source.begin(state, goal)
    return GoalPose(*source._to_local_goal(state))


def trajectory_digest(points):
    values = np.asarray(points, dtype=np.float32)
    digest = hashlib.sha256(str(values.shape).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def student_candidates(model, bev, goal, state, *, with_cache=False):
    """一次前向导出全部原生候选，选头/首停与公开predict语义相同。"""
    if bev.camera_projection != "per_view_v2":
        raise ValueError("学生只接受per_view_v2实际传感器BEV")
    model.eval()
    device = next(model.parameters()).device
    contexts = []
    hook = model.context_norm.register_forward_hook(
        lambda _module, _args, output: contexts.append(output.detach())) if with_cache else None
    try:
        prediction = model.forward_candidates(
            torch.as_tensor(bev.data, device=device, dtype=torch.float32)[None],
            torch.tensor([[goal.x, goal.y, goal.yaw]], device=device, dtype=torch.float32),
            torch.tensor([[state.v, state.omega]], device=device, dtype=torch.float32))
    finally:
        if hook is not None:
            hook.remove()
    if not all(torch.isfinite(values).all() for values in (
            prediction.points, prediction.stop_logits, prediction.outcome_logits)):
        raise ValueError("学生轨迹/停止/内部评分存在非有限数值")
    paths = []
    for points, logits in zip(prediction.points[0], prediction.stop_logits[0], strict=True):
        stop = torch.nonzero(logits.sigmoid() >= model.stop_threshold, as_tuple=False)
        length = int(stop[0, 0]) + 1 if stop.numel() else model.max_horizon
        paths.append(Trajectory(points[:length].cpu().numpy(), model.dt))
    if any(not np.isfinite(path.points).all() or path.horizon == 0 for path in paths):
        raise ValueError("学生候选非有限或为空")
    result = (paths, int(prediction.selected[0]), prediction.utility[0].cpu().numpy())
    if not with_cache:
        return result
    if len(contexts) != 1:
        raise ValueError("评分银行必须缓存同一次唯一编码的上下文")
    cache = dict(student_context=contexts[0][0].cpu().numpy().copy(),
                 student_points=prediction.points[0].cpu().numpy().copy(),
                 student_stop_logits=prediction.stop_logits[0].cpu().numpy().copy())
    return (*result, cache)


class RecordingTeacherSource(AblationSource):
    """仅离线收集查询；继承已复现的纯神经组合行为。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contexts = []

    def next_trajectory(self, state):
        capture = self.sensor_pipeline.capture_bev
        observations = []

        def recorded(*args):
            observations.append(capture(*args))
            return observations[-1]

        with patch.object(self.sensor_pipeline, "capture_bev", recorded):
            result = super().next_trajectory(state)
        if len(observations) != 1:
            raise ValueError("每次教师查询必须只有一次实际感知")
        self.contexts.append(NeuralContext(self.mpc.search_counts.get("solves", 0),
            deepcopy(state), deepcopy(self.mpc), deepcopy(self.sensor_pipeline), observations[0]))
        return result


class StudentSource(NetworkSource):
    def __init__(self, pipeline, model, budget, mpc, vehicle, *, record=False):
        super().__init__(pipeline, model)
        self.budget, self.mpc, self.vehicle = budget, mpc, vehicle
        self.record_contexts = record
        self.contexts, self.call_ms, self.decisions = [], [], []
        self.sensor_ms, self.network_ms = [], []
        self.counts = Counter()

    def next_trajectory(self, state):
        self.budget.check()
        before = time.perf_counter_ns()
        bev = self.sensor_pipeline.capture_bev(state.x, state.y, state.yaw)
        self.sensor_ms.append((time.perf_counter_ns() - before) / 1e6)
        self.mpc.observe(occupied_in_world(bev, state), self.vehicle.length, self.vehicle.width, bev.resolution)
        network_start = time.perf_counter_ns()
        paths, chosen, utility = student_candidates(self.model, bev, local_goal(state, self._goal), state)
        self.network_ms.append((time.perf_counter_ns() - network_start) / 1e6)
        selected = paths[chosen]
        global_path = Trajectory(self._to_global(selected.points, state), selected.dt)
        self.counts[self.model.head_names[chosen]] += 1
        self.decisions.append(dict(step=self.mpc.search_counts.get("solves", 0),
            selected=chosen, utility=utility.tolist(), local_sha256=trajectory_digest(selected.points),
            global_sha256=trajectory_digest(global_path.points)))
        if self.record_contexts:
            self.contexts.append(NeuralContext(self.mpc.search_counts.get("solves", 0),
                deepcopy(state), deepcopy(self.mpc), deepcopy(self.sensor_pipeline), bev))
        elapsed = (time.perf_counter_ns() - before) / 1e6
        self.call_ms.append(elapsed)
        return global_path, elapsed


class HeldCandidateSource(NetworkSource):
    """离线判分始终保持原候选对象；感知只更新原MPC观测。"""

    def __init__(self, pipeline, path, first_bev, budget, mpc, vehicle):
        super().__init__(pipeline, None)
        self.path, self.first_bev, self.budget = path, first_bev, budget
        self.mpc, self.vehicle = mpc, vehicle

    def next_trajectory(self, state):
        self.budget.check()
        if self.first_bev is None:
            bev = self.sensor_pipeline.capture_bev(state.x, state.y, state.yaw)
        else:
            bev, self.first_bev = self.first_bev, None
        self.mpc.observe(occupied_in_world(bev, state), self.vehicle.length, self.vehicle.width, bev.resolution)
        return self.path, 0.


def held_execution(context, path, *, goal, vehicle, engine_kwargs, margin_checker, budget, max_steps):
    controller = deepcopy(context.mpc)
    source = HeldCandidateSource(deepcopy(context.pipeline), path, context.bev, budget, controller, vehicle)
    engine = MarginAuditEngine(mpc=controller, source=source, max_steps=max_steps,
                               planning_checker=margin_checker, **engine_kwargs)
    with patch.object(controller, "reset", lambda: None):
        result = engine.run(context.state, goal)
    states = np.asarray([context.state.to_array(), *[state.to_array() for state in result.record.states]])
    commands = np.asarray([[command.v, command.omega] for command in result.record.cmds]).reshape(-1, 2)
    initial_bad = not margin_checker.pose_free(context.state.x, context.state.y, context.state.yaw)
    return dict(success=bool(result.success), collision=bool(result.collision), failure=result.failure,
                steps=result.steps, final_pos_err=result.final_pos_err, final_yaw_err=result.final_yaw_err,
                margin_steps=int(initial_bad) + sum(engine.margin_violations),
                states=states, commands=commands)
