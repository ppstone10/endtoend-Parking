"""仅在新方案集未选中替代时评估正在执行的网络轨迹。"""

import argparse
from copy import deepcopy
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from experiments import portfolio_remaining as study
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from sim import DifferentialDriveModel


CONTROL_INDICES = (121, 146, 186, 206, 223, 264, 290, 298)


def preview_retained(mpc, state):
    """副本必须使用其当前轨迹对象，保留原游标和热启动。"""
    controller = deepcopy(mpc)
    reference = controller._progress_traj
    dynamics = DifferentialDriveModel(max_v=controller.max_v, max_omega=controller.max_omega)
    poses = [state.to_array()[:3]]
    for _ in range(controller.horizon):
        state = dynamics.step(state, controller.compute(reference, state), controller.dt)
        poses.append(state.to_array()[:3])
    return np.asarray(poses)


class PreviousReferenceSource(study.ObservedSource):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.used_previous = False

    def next_trajectory(self, state):
        self.budget.check()
        before = time.perf_counter_ns()
        bev = self.sensor_pipeline.capture_bev(state.x, state.y, state.yaw)
        parent = short.predict_global(self.predictors[0], bev, state, self._goal)
        returns = short.occupied_in_world(bev, state)
        primary = self._features(returns, short.preview_candidate(self.mpc, state, parent), parent)
        score = float(short.probabilities(*self.head, primary[None])[0])
        selected, arm = parent, "position"
        if score >= self.trigger:
            paths, _, features = self._options(bev, state, self.mpc, parent, primary, returns)
            scores = short.probabilities(*self.head, features)
            chosen = study.select(features, scores, self.trigger, self.gap)
            selected, arm = paths[chosen], short.ARMS[chosen]
            previous = self.mpc._progress_traj
            if chosen == 0 and not self.used_previous and previous is not None:
                retained = self._features(returns, preview_retained(self.mpc, state), previous)
                both = np.stack((primary, retained))
                scores = short.probabilities(*self.head, both)
                if study.select(both, scores, self.trigger, self.gap) == 1:
                    selected, arm = previous, "previous"
        self.used_previous = arm == "previous"
        self.counts[arm] += 1
        elapsed = (time.perf_counter_ns() - before) / 1e6
        self.call_ms.append(elapsed)
        return selected, elapsed


def run(output, resume, full_panel=False):
    original = full.checked_inputs

    def identities():
        protocol, baseline, short_replays, hashes = original()
        hashes[str(Path(__file__).resolve())] = short.sha256(Path(__file__))
        return protocol, baseline, short_replays, hashes

    with patch.object(full, "checked_inputs", identities), patch.object(
            study, "ObservedSource", PreviousReferenceSource), patch.object(
            study, "SAFETY_CONTROLS", CONTROL_INDICES):
        study.run(output, "full" if full_panel else "screen", .65, .35, resume, 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.resume, args.full)
