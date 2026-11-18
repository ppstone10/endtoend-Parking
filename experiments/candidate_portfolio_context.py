"""只在仿真实验中创建同输入、同控制器上下文的策略分支。"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from experiments.recovery_execution import MarginAuditEngine, record_arrays, verify_network_suffix
from interfaces import GoalPose, Trajectory, VehicleState
from runtime import NetworkSource


@dataclass
class ObservedContext:
    step: int
    state: VehicleState
    mpc: object
    post_capture_pipeline: object
    bev: object
    parent_trajectory: Trajectory


def predict_global(model, bev, state, goal):
    """与 NetworkSource 使用同一浮点坐标和公开推理入口。"""
    source = NetworkSource(None, model)
    source.begin(state, goal)
    local_goal = GoalPose(*source._to_local_goal(state))
    local = model.predict(bev, local_goal, state)
    return Trajectory(NetworkSource._to_global(local.points, state), local.dt)


class ObservedParent(MarginAuditEngine):
    def run(self, start, goal):
        self.contexts = []
        self.margin_violations = []
        pipeline = self.source.sensor_pipeline
        capture, predict = pipeline.capture_bev, self.source.next_trajectory
        cached_bev = None

        def observe_capture(*args):
            nonlocal cached_bev
            cached_bev = capture(*args)
            return cached_bev

        def observe_prediction(state):
            self.budget.check()
            step = len(self.margin_violations)
            trajectory, elapsed = predict(state)
            self.contexts.append(ObservedContext(step, deepcopy(state), deepcopy(self.mpc),
                                                 deepcopy(pipeline), cached_bev, trajectory))
            # 去掉克隆对象上的观察闭包，后续感知继续克隆原随机流。
            self.contexts[-1].post_capture_pipeline.__dict__.pop("capture_bev", None)
            return trajectory, elapsed

        pipeline.capture_bev = observe_capture
        self.source.next_trajectory = observe_prediction
        try:
            return super().run(start, goal)
        finally:
            del pipeline.capture_bev
            del self.source.next_trajectory


class ReplayFirstSource(NetworkSource):
    def __init__(self, pipeline, model, trajectory, budget):
        super().__init__(pipeline, model)
        self.first_trajectory = trajectory
        self.budget = budget

    def next_trajectory(self, state):
        self.budget.check()
        if self.first_trajectory is None:
            return super().next_trajectory(state)
        trajectory, self.first_trajectory = self.first_trajectory, None
        return trajectory, 0.


def choose_context(contexts, parent_result, margin_violations):
    if parent_result.collision:
        first_margin_loss = next((i for i, flag in enumerate(margin_violations) if flag), None)
        cut = max((first_margin_loss if first_margin_loss is not None else parent_result.steps - 1) - 10, 0)
    else:
        cut = parent_result.steps // 2
    return max((c for c in contexts if c.step <= cut), key=lambda c: c.step)


def run_branch(context, model, goal, engine_kwargs, budget, max_steps):
    trajectory = predict_global(model, context.bev, context.state, goal)
    mpc = deepcopy(context.mpc)
    mpc.reset = lambda: None
    source = ReplayFirstSource(deepcopy(context.post_capture_pipeline), model, trajectory, budget)
    engine = MarginAuditEngine(mpc=mpc, source=source, max_steps=max_steps, **engine_kwargs)
    result = engine.run(context.state, goal)
    return result, engine.margin_violations, trajectory


def summarize_branch(context, goal, result, margin, trajectory):
    states, commands = record_arrays(result)
    prefix = states[:10]
    terminal = prefix[-1, :2] if len(prefix) else context.state.to_array()[:2]
    target = np.array([goal.x, goal.y])
    change = np.linalg.norm(context.state.to_array()[:2] - target) - np.linalg.norm(terminal - target)
    return dict(success=bool(result.success), collision=bool(result.collision), failure=result.failure,
                steps=result.steps, margin_steps=int(sum(margin)), next10_margin_steps=int(sum(margin[:10])),
                next10_collided=bool(result.collision and result.steps <= 10),
                next10_progress_m=float(change), endpoint_error_m=result.final_pos_err,
                endpoint_error_rad=result.final_yaw_err,
                states=states, commands=commands, reference=trajectory.points)


def validate_parent_branch(result, continued, context, trajectory):
    np.testing.assert_array_equal(trajectory.points, context.parent_trajectory.points)
    verify_network_suffix(result, continued, context.step)
