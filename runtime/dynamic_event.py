"""研究入口的一次占用突变；世界、感知与执行判分共享控制步时钟。"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math

import numpy as np

from interfaces import VehicleState
from sim.obstacles import CircleObstacle


def bev_digest(data):
    return hashlib.sha256(np.ascontiguousarray(data).tobytes()).hexdigest()


class OccupancyEventClock:
    def __init__(self, env, start, goal, event, physical, margin, *, trigger_progress=None):
        self.env, self.start, self.goal, self.event = env, start, goal, event
        self.physical, self.margin = physical, margin
        self.trigger_progress = trigger_progress if trigger_progress is not None else (event.trigger_progress if event else None)
        if self.trigger_progress is not None and not 0 < self.trigger_progress < 1:
            raise ValueError('事件比例必须在(0,1)')
        self.step_count = 0
        self.steps, self.queries = [], []
        self.applied = None
        self.obstacle = None
        self.shadow_queries = 0

    def progress(self, state):
        dx, dy = self.goal.x - self.start.x, self.goal.y - self.start.y
        denominator = dx * dx + dy * dy
        if denominator <= 0: raise ValueError('事件进度需要不同起点和目标')
        return float(np.clip(((state.x - self.start.x) * dx + (state.y - self.start.y) * dy) / denominator, 0., 1.))

    def update(self, state):
        if self.event is None or self.applied is not None or self.progress(state) < self.trigger_progress:
            return
        if self.event.action != 'add_circle_obstacle': raise ValueError('不支持的占用事件')
        self.obstacle = CircleObstacle(self.event.x, self.event.y, self.event.radius, kind=self.event.obstacle_kind)
        self.env.obstacles.append(self.obstacle)
        self.applied = dict(step=self.step_count, time_seconds=self.step_count * .1,
            progress=self.progress(state), trigger_progress=self.trigger_progress,
            pose=state.to_array()[:3].tolist(), spawn_physical_overlap=not self.physical.pose_free(state.x, state.y, state.yaw),
            spawn_margin_overlap=not self.margin.pose_free(state.x, state.y, state.yaw))

    def advance(self, model, state, command, dt):
        if not math.isclose(dt, .1, rel_tol=0., abs_tol=1e-12):
            raise ValueError('研究事件只接受固定dt=.1')
        self.update(state)
        following = model.step(state, command, dt)
        a, b = state.to_array()[:3], following.to_array()[:3]
        self.steps.append(dict(step=self.step_count, event_active=self.applied is not None,
            collision=not self.physical.swept_segment_free(a, b), margin_free=self.margin.swept_segment_free(a, b)))
        self.step_count += 1
        return following

    def capture(self, original_capture, pipeline, x, y, yaw):
        self.update(VehicleState(x, y, yaw))
        assert pipeline.lidar_sensor.env is self.env and pipeline.camera_sensor.env is self.env
        shadow_bev = None
        if self.applied is not None and self.shadow_queries < 3:
            shadow = deepcopy(pipeline)
            assert shadow.lidar_sensor.env is shadow.camera_sensor.env
            shadow.lidar_sensor.env.obstacles.remove(self.obstacle)
            # 绕过live对象的实例patch，副本RNG不推进实际传感器随机流。
            shadow_bev = type(shadow).capture_bev(shadow, x, y, yaw)
            self.shadow_queries += 1
        bev = original_capture(x, y, yaw)
        self.queries.append(dict(step=self.step_count, event_active=self.applied is not None,
            bev_sha256=bev_digest(bev.data), shadow_sha256=bev_digest(shadow_bev.data) if shadow_bev else None,
            changed_cells=int(np.count_nonzero(bev.data != shadow_bev.data)) if shadow_bev else None))
        return bev


class TimedVehicleModel:
    def __init__(self, model, clock):
        self.model, self.clock = model, clock

    def step(self, state, command, dt):
        return self.clock.advance(self.model, state, command, dt)
