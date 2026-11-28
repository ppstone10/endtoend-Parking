"""独立研究引擎：完整神经驾驶到位后执行停车完成观察。"""
from __future__ import annotations

from dataclasses import replace
import math

from interfaces import Trajectory
from runtime.engine import ClosedLoopEngine
from runtime.parking_completion import ParkingCompletion


class ParkingCompletionEngine(ClosedLoopEngine):
    """原驾驶预算不变；到位后只允许零速保持，不隐式恢复或修正位姿。"""

    def __init__(self, *, completion_check=lambda: None, **kwargs):
        super().__init__(**kwargs)
        self.completion_check = completion_check
        self.completion_evidence = None

    def run(self, start, goal):
        result = super().run(start, goal)
        evidence = dict(driving_steps=result.steps, pose_success=bool(result.success),
                        completion_steps=0, held_seconds=0., complete=False,
                        max_abs_v=.01, max_abs_omega=.01, hold_seconds=2.)
        self.completion_evidence = evidence
        if not result.success:
            return replace(result, meta={**result.meta, 'parking_completion': evidence})
        completion = ParkingCompletion(self.terminal.tol_pos, self.terminal.tol_yaw)
        state = result.record.states[-1]
        # 只复制已实际执行的参考用于日志，不生成、修改或重新跟踪任何轨迹点。
        reference = Trajectory(result.record.plans[-1], self.mpc.dt)
        collision = False
        failure = 'completion_timeout'
        for _ in range(math.ceil(completion.hold_seconds / self.mpc.dt)):
            self.completion_check()
            command = completion.command(state, goal)
            if command is None:
                failure = 'completion_pose_lost'
                break
            following = self.vehicle_model.step(state, command, self.mpc.dt)
            collision = self._check_collision(state, following)
            result.record.log(following, command, reference, reference, collision)
            completion.observe(following, goal, self.mpc.dt)
            evidence['completion_steps'] += 1
            state = following
            if collision:
                failure = 'collision'
                break
            if not self.terminal.reached(state, goal):
                failure = 'completion_pose_lost'
                break
            if completion.complete:
                failure = None
                break
        evidence.update(held_seconds=completion.held_seconds, complete=failure is None)
        return replace(result, success=failure is None, failure=failure, collision=collision,
                       steps=result.record.n_steps, parking_time=result.record.n_steps * self.mpc.dt,
                       final_pos_err=self.terminal.pos_err(state, goal),
                       final_yaw_err=self.terminal.yaw_err(state, goal),
                       path_length=result.record.path_length(), tracking_rms=result.record.tracking_rms(),
                       meta={**result.meta, 'parking_completion': evidence})
