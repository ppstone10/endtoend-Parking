"""Run the current A mainline with a live experiment plot for one S4 task."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import shared_planner_benefit as benefit
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.shared_planner_bank import engine_arguments
from runtime.parking_episode import ParkingCompletionEngine
from sim import Maneuver, NoiseLevel, TaskSampler, TaskType
from sim.vehicle_config import load_vehicle_config
from training.reporting import atomic_write_json


DT = 0.1
ROOT_SEED = 20261127
VEHICLE_PATH = Path('configs/vehicles/tracked_drill_rig.json')
TASK_TYPES = (TaskType.T1_NEAR, TaskType.T2_MEDIUM, TaskType.T3_LONG)


class ObservedParkingEngine(ParkingCompletionEngine):
    def __init__(self, plot, **kwargs):
        super().__init__(**kwargs)
        self.plot = plot

    def _check_collision(self, previous, state):
        hit = super()._check_collision(previous, state)
        self.plot.advance(state, self.mpc.dt, hit, self.completion_evidence is not None)
        return hit


class ObservedPortfolio(benefit.RecordedPortfolio):
    def __init__(self, plot, *args):
        super().__init__(*args)
        self.plot = plot
        self.bev = None
        self.references = []
        self.network_inputs = []

    def _predict(self, model, name, bev, state):
        if name == benefit.NAMES[0]:
            self.bev = bev
        return super()._predict(model, name, bev, state)

    def next_trajectory(self, state):
        self.bev = None
        path, elapsed = super().next_trajectory(state)
        if self.bev is None:
            raise RuntimeError('Selected reference has no sensor BEV')
        self.references.append(path.points.copy())
        self.network_inputs.append(self.bev.data.copy())
        self.plot.show_reference(path.points, self.bev, self.mpc.dt)
        return path, elapsed


def run(output, sample_index, *, headless, task_type=TaskType.T1_NEAR):
    if headless:
        matplotlib.use('Agg')
    from viz.live_parking import LiveParkingPlot, ParkingWindowClosed

    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now().astimezone()
    vehicle = load_vehicle_config(VEHICLE_PATH)
    sampler = TaskSampler(seed=ROOT_SEED, vehicle_length=vehicle.length, vehicle_width=vehicle.width,
                          collision_margin=vehicle.collision_margin)
    task = sampler.sample('S4_dump_area', task_type, sample_index, maneuver=Maneuver.REVERSE,
                          adjacent_occupancy=1, noise_level=NoiseLevel.LOW)
    metadata = task.to_metadata()
    metadata['dataset'] = {'vehicle_model': vehicle.to_metadata(), 'selected_goal': task.goal.to_metadata()}
    task_spec = reconstruct_dataset_task(metadata, root_seed=ROOT_SEED, vehicle=vehicle)

    base = benefit.old
    checkpoint = base.short.MODELS['position']
    model_config = base.short.load_model_checkpoint(checkpoint).model_config
    _, predictors, _ = base.load_predictors({'checkpoint': checkpoint, 'model_config': model_config}, benefit.NAMES)
    _, sensors = base.sensor_components(task_spec.task, vehicle, model_config=model_config)
    settings, margin = engine_arguments(task_spec, vehicle)
    controller = base.ProfiledMPC(dt=DT, horizon=10, seed=sample_index, **vehicle.mpc_kwargs())
    plot = LiveParkingPlot(task_spec.task, vehicle, interactive=not headless)
    budget = base.RunBudget(output, 120)
    source = ObservedPortfolio(plot, sensors, predictors, benefit.NAMES, budget, controller,
                               base.short.load_head(base.full.HEAD), vehicle)
    engine = ObservedParkingEngine(plot, mpc=controller, source=source, max_steps=600,
                                   completion_check=budget.check, **settings)
    try:
        result = engine.run(task_spec.task.start, task_spec.goal)
    except ParkingWindowClosed:
        atomic_write_json(output/'result.json', {'status': 'window_closed', 'steps': plot.step})
        print(f'Window closed after {plot.step} steps', flush=True)
        return

    record = result.record
    if record.n_steps != plot.step:
        raise RuntimeError('Plot and experiment step counts differ')
    states = np.asarray([task_spec.task.start.to_array(), *[state.to_array() for state in record.states]])
    commands = np.asarray([[cmd.v, cmd.omega] for cmd in record.cmds]).reshape(-1, 2)
    travel = np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1)
    speed = states[1:, 3]
    direction = np.sign(speed[np.abs(speed) >= .05])
    start_distance = float(np.hypot(task.start.x-task.goal.x, task.start.y-task.goal.y))
    margin_steps = int(not margin.pose_free(*states[0, :3])) + sum(
        not margin.swept_segment_free(a[:3], b[:3]) for a, b in zip(states[:-1], states[1:], strict=True))
    for decision, reference in zip(source.decisions, source.references, strict=True):
        if decision['global_sha256'] != benefit.trajectory_digest(reference):
            raise RuntimeError('Displayed reference does not match the selected trajectory')
        step = decision['step']
        if step < record.n_steps:
            np.testing.assert_array_equal(reference, record.plans[step])
    np.savez_compressed(output/'episode.npz', states=states, commands=commands,
                        collisions=np.asarray(record.collisions, dtype=bool),
                        bevs=np.asarray(source.network_inputs),
                        **{f'reference_{i}': points for i, points in enumerate(source.references)})
    plot.finish(result, output/'experiment.png')
    model_paths = [checkpoint, base.short.MODELS['continued'], base.short.MODELS['no_position'], base.full.HEAD]
    atomic_write_json(output/'result.json', {
        'status': 'finished', 'run_started_at': started.isoformat(timespec='seconds'), 'arm': 'A',
        'task': task.task_id, 'scene_seed': ROOT_SEED, 'mpc_seed': sample_index, 'target': task.goal.spot_id,
        'task_type': task.task_type.value, 'start_to_goal_m': start_distance,
        'path_length_m': float(travel.sum()), 'forward_distance_m': float(travel[speed > 0].sum()),
        'reverse_distance_m': float(travel[speed < 0].sum()),
        'direction_changes_at_0_05_mps': int(np.count_nonzero(np.diff(direction))),
        'interactive': not headless, 'model_sha256': {str(path): benefit.digest(path) for path in model_paths},
        'steps': result.steps, 'display_steps': plot.step, 'simulation_seconds': result.parking_time,
        'success': bool(result.success), 'failure': result.failure, 'collision': bool(result.collision),
        'margin_steps': int(margin_steps), 'final_position_error_m': result.final_pos_err,
        'final_yaw_error_rad': result.final_yaw_err, 'parking_completion': result.meta['parking_completion'],
        'references': source.decisions,
    })
    print(f'{task.task_id}: {result.steps} steps, {len(source.decisions)} replans, '
          f'success={result.success}, collision={result.collision}', flush=True)
    plot.wait_until_closed()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--sample-index', type=int, default=270001)
    parser.add_argument('--task-type', choices=[task.value for task in TASK_TYPES], default=TaskType.T1_NEAR.value)
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('--output must be a new directory')
    run(args.output, args.sample_index, headless=args.headless, task_type=TaskType(args.task_type))
