"""显式到位后零速请求与持续观察；不修改默认闭环或规划轨迹。"""
from __future__ import annotations

import math

from interfaces import ControlCmd, GoalPose, VehicleState
from runtime.termination import TerminalChecker


class ParkingCompletion:
    def __init__(self, tol_pos, tol_yaw, *, max_abs_v=.01, max_abs_omega=.01, hold_seconds=2.):
        values = (tol_pos, tol_yaw, max_abs_v, max_abs_omega, hold_seconds)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('停车完成容差、速度及保持时长必须有限且为正')
        self.pose = TerminalChecker(tol_pos, tol_yaw)
        self.max_abs_v = float(max_abs_v)
        self.max_abs_omega = float(max_abs_omega)
        self.hold_seconds = float(hold_seconds)
        self.reset()

    def reset(self):
        self.active = False
        self.held_seconds = 0.

    @property
    def complete(self):
        return self.active and self.held_seconds + 1e-12 >= self.hold_seconds

    def command(self, state: VehicleState, goal: GoalPose) -> ControlCmd | None:
        if not self.pose.reached(state, goal):
            self.reset()
            return None
        self.active = True
        return ControlCmd(0., 0.)

    def observe(self, state: VehicleState, goal: GoalPose, dt: float):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('停车观察dt必须有限且为正')
        if not self.active:
            return
        if not self.pose.reached(state, goal):
            self.reset()
            return
        if abs(state.v) <= self.max_abs_v and abs(state.omega) <= self.max_abs_omega:
            self.held_seconds += dt
        else:
            self.held_seconds = 0.
