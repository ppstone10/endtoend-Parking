"""S4参考覆盖诊断：只由首帧BEV规划，比较单周期替换与持续参考。"""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import portfolio_cell_clear_recovery as recovery
from experiments import portfolio_continuation as replay
from experiments import portfolio_occupancy_study as occupancy
from experiments import portfolio_preference_data as collection
from experiments import portfolio_selective_value as selective
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from interfaces import GoalPose, Trajectory
from planner import HybridAStarPlanner
from sim import ParkingEnvironment, VehicleConfig
from sim.obstacles import CircleObstacle
from training.reporting import atomic_write_json


def perceived_reference(bev, state, goal, vehicle):
    """感知点以格外接圆表示；未观测障碍不在此局部模型中。"""
    row, col = np.nonzero(bev.data[bev.channels.index('occupancy')] > 0)
    front, _back, _left, right = bev.extent
    points = np.column_stack((front - (row + .5) * bev.resolution,
                              -right + (col + .5) * bev.resolution))
    radius = bev.resolution / np.sqrt(2.)
    env = ParkingEnvironment(world_size=4 * max(bev.extent) + 2 * vehicle.length,
        obstacles=[CircleObstacle(float(x), float(y), radius) for x, y in points])
    c, s = np.cos(state.yaw), np.sin(state.yaw)
    dx, dy = goal.x - state.x, goal.y - state.y
    local_goal = GoalPose(c * dx + s * dy, -s * dx + c * dy, goal.yaw - state.yaw)
    config = vehicle.planner_kwargs()
    config.update(collision_margin=0., max_planning_time_s=2., max_expansions=4000)
    planner = HybridAStarPlanner(env, **config)
    from interfaces import VehicleState
    path = planner.plan(VehicleState(0., 0., 0., state.v, state.omega), local_goal)
    values = np.asarray(path.points).copy()
    x, y = values[:, 0].copy(), values[:, 1].copy()
    values[:, 0] = state.x + c * x - s * y
    values[:, 1] = state.y + s * x + c * y
    values[:, 2] += state.yaw
    return Trajectory(values, path.dt), len(points)


class PerceivedPlanSource(recovery.CellClearRecoverySource):
    hold = False

    def begin(self, start, goal):
        super().begin(start, goal)
        self.probe_plan = None
        self.probe_status = None
        self.probe_calls = 0

    def next_trajectory(self, state):
        captured = []
        capture = self.sensor_pipeline.capture_bev
        def remember(*args):
            bev = capture(*args); captured.append(bev); return bev
        started = time.perf_counter()
        counts = self.counts.copy()
        with patch.object(self.sensor_pipeline, 'capture_bev', new=remember):
            original, _ms = super().next_trajectory(state)
        if self.probe_status is None:
            try:
                self.probe_plan, point_count = perceived_reference(captured[0], state, self._goal, self.vehicle)
                self.probe_status = dict(status='planned', points=point_count, reference_points=len(self.probe_plan.points))
            except (RuntimeError, ValueError) as exc:
                self.probe_status = dict(status='unavailable', reason=str(exc))
        use_plan = self.probe_plan is not None and (self.hold or self.probe_calls == 0)
        self.probe_calls += 1
        if use_plan:
            arm, = self.counts - counts
            self.counts[arm] -= 1
            if not self.counts[arm]:
                del self.counts[arm]
            self.counts['perceived_plan'] += 1
            self.used_previous = False
        ms = (time.perf_counter() - started) * 1000
        self.call_ms[-1] = ms
        return (self.probe_plan if use_plan else original), ms


def run(root):
    output = root / 'perceived-plan-probe'
    output.mkdir(exist_ok=False)
    protocol, baseline, hashes = occupancy.inputs()
    train_path = replay.TRAIN
    train, train_manifest = DatasetGenerator.load(train_path), load_dataset_manifest(train_path)
    val_path = Path(protocol['data'])
    validation, val_manifest = DatasetGenerator.load(val_path), load_dataset_manifest(val_path)
    # Select only existing training parents, without their outcome labels.
    old = paired.read(selective.LABELS / 'report.json')
    parents = sorted(t['index'] for t in old['tasks'] if t['scene'].startswith('S4_'))[:3]
    cases = [('train', i) for i in parents] + [('development', i) for i in (172, 184, 192)]
    for path in (Path(__file__), train_path, train_path.with_name('manifest.json'), selective.LABELS / 'report.json'):
        hashes[str(path.resolve())] = occupancy.short.sha256(path)
    atomic_write_json(output / 'plan.json', dict(task='T-155706', hashes=hashes, cases=cases,
        methods=['once', 'hold'], information='first_bev_only_no_gt_planning', stage_limit_seconds=300))
    vehicle = VehicleConfig(**val_manifest['vehicle_model'])
    with exploration_lock(root):
        parent = root / 'corridor' / 'execution.json'
        used = paired.read(parent)['active_elapsed_seconds']
        budget = occupancy.full.EvaluationBudget(occupancy.BUDGET_SECONDS, used, output)
        started = time.perf_counter()
        def verify():
            occupancy.attribution.verify_hashes(hashes)
            if time.perf_counter() - started >= 300:
                raise TimeoutError('感知规划诊断预检上限到达')
        store = ExplorationStore(output, verify, budget)
        _, models, head = collection.load_models(protocol)
        rows = []
        try:
            for scope, index in cases:
                data, manifest = (train, train_manifest) if scope == 'train' else (validation, val_manifest)
                for method in ('once', 'hold'):
                    def evaluate(_):
                        with patch.object(PerceivedPlanSource, 'hold', method == 'hold'):
                            result, source, _mpc, _goal = selective.execute(index, data, manifest, vehicle,
                                models, head, protocol, budget, PerceivedPlanSource)
                        return dict(scope=scope, index=index, task_id=data['task_meta'][index]['task_id'],
                            method=method, plan=source.probe_status, portfolio_counts=dict(source.counts),
                            **{k:getattr(result,k) for k in ('success','collision','failure','steps','final_pos_err','final_yaw_err')})
                    row, _ = store.execute(f'{scope}-{index}-{method}', evaluate)
                    rows.append(row)
                    print(scope, index, method, row['failure'] or 'success', row['plan'], flush=True)
            atomic_write_json(output / 'report.json', dict(status='completed', rows=rows,
                elapsed_seconds=time.perf_counter()-started, cumulative_seconds=budget.elapsed(), promoted=False))
        finally:
            budget.save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output)
