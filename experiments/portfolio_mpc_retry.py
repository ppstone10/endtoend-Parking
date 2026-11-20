"""感知触发的CEM搜索对照，独立于默认闭环。"""

import argparse
from collections import Counter
from copy import copy, deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import portfolio_remaining as study
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.exploration_store import verify_unit
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.portfolio_previous_reference import PreviousReferenceSource
from experiments.reference_event_probe import rollout_controls
from training.reporting import atomic_write_json


BASELINE = full.ROOT / "portfolio-remaining-previous-full-20261118"
PANEL = full.ROOT / "portfolio-scene-diagnosis-20261118/diagnosis-plan.json"


class PerceivedRetryMPC(FutureReferenceMPC):
    """在同一网络参考下，用当前BEV比较名义控制与一次高预算搜索。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.points = np.empty((0, 2))
        self.search_counts = Counter()

    def observe(self, points, length, width, resolution):
        self.points = points
        self.half_extent = np.array([length, width]) * .5
        self.cell_radius = resolution / np.sqrt(2.)

    def _gaps(self, state, controls):
        prefix = min(6, self.horizon)
        poses = np.vstack((state.to_array()[:3], rollout_controls(state, controls[:2 * prefix], self.dt)))
        swept = np.empty((2 * prefix + 1, 3))
        swept[::2] = poses
        swept[1::2] = .5 * (poses[1:] + poses[:-1])
        delta = self.points[None] - swept[:, None, :2]
        c, s = np.cos(swept[:, 2, None]), np.sin(swept[:, 2, None])
        forward = np.abs(delta[..., 0] * c + delta[..., 1] * s) - self.half_extent[0]
        side = np.abs(-delta[..., 0] * s + delta[..., 1] * c) - self.half_extent[1]
        return np.maximum(forward, side).min(axis=1)

    def _solve(self, initial, ref, state):
        nominal = super()._solve(initial, ref, state)
        self.search_counts["solves"] += 1
        if len(self.points) == 0:
            return nominal
        gaps = self._gaps(state, nominal)
        minimum = gaps[1:].min()
        if minimum > self.cell_radius or minimum > gaps[0] - .02:
            return nominal

        self.search_counts["attempted"] += 1
        retry = copy(self)
        retry._rng = deepcopy(self._rng)
        retry.population = 320
        alternative = super(PerceivedRetryMPC, retry)._solve(initial, ref, state)
        alternate_gaps = self._gaps(state, alternative)
        if alternate_gaps[1:].min() < minimum + .025 or alternate_gaps[1:3].min() < gaps[1:3].min() - .01:
            return nominal
        movement = np.abs(np.stack((nominal, alternative))[:, 0::2]).sum(axis=1) * self.dt
        if movement[1] < .5 * movement[0]:
            return nominal
        cost, retry_cost = self._batch_cost(np.stack((nominal, alternative)), ref, state)
        if retry_cost > cost + max(.5, .25 * cost):
            return nominal
        self.search_counts["accepted"] += 1
        return alternative


class ObservedRetrySource(PreviousReferenceSource):
    def next_trajectory(self, state):
        capture = self.sensor_pipeline.capture_bev

        def observe(*args):
            bev = capture(*args)
            self.mpc.observe(short.occupied_in_world(bev, state), self.vehicle.length,
                             self.vehicle.width, bev.resolution)
            return bev

        with patch.object(self.sensor_pipeline, "capture_bev", new=observe):
            return super().next_trajectory(state)


def run(output, resume, full_panel):
    frozen = paired.read(BASELINE / "plan.json")
    baseline_path = BASELINE / "report.json"
    baseline = full.by_index(paired.read(baseline_path)["episodes"])
    panel_indices = paired.read(PANEL)["indices"]
    controls = [i for i in panel_indices if baseline[i]["success"]]
    if len(controls) != 20 or len(set(panel_indices)) != 46:
        raise ValueError("定向面板身份不一致")
    old_inputs = full.checked_inputs
    old_evaluate = paired.evaluate_case
    controller = None

    def identities():
        protocol, expected, replays, hashes = old_inputs()
        baseline_hashes = frozen["hashes"]
        if baseline_hashes | hashes != baseline_hashes:
            raise ValueError("冻结基线身份变化")
        for path, expected_hash in (baseline_hashes.items() - hashes.items()):
            if short.sha256(Path(path)) != expected_hash:
                raise ValueError(f"冻结输入变化：{path}")
        updates = (BASELINE / "plan.json", baseline_path, PANEL, Path(__file__),
                   Path("experiments/reference_event_probe.py"))
        hashes.update(baseline_hashes)
        hashes.update({str(path.resolve()): short.sha256(path) for path in updates})
        return {**protocol, "tracking_study": "perceived_retry"}, expected, replays, hashes

    def build_controller(**kwargs):
        nonlocal controller
        controller = PerceivedRetryMPC(**kwargs)
        return controller

    def evaluate(*args, **kwargs):
        row = old_evaluate(*args, **kwargs)
        row["mpc_search"] = dict(controller.search_counts)
        return row

    with patch.multiple(study, OLD=baseline_path, SAFETY_CONTROLS=controls, ObservedSource=ObservedRetrySource), \
            patch.object(full, "checked_inputs", identities), \
            patch.object(short, "FutureReferenceMPC", build_controller), \
            patch.object(paired, "evaluate_case", evaluate):
        study.run(output, "full" if full_panel else "screen", .65, .35, resume, 0)


def audit(output):
    plan, report = paired.read(output / "plan.json"), paired.read(output / "report.json")
    if report["status"] != "completed" or plan["protocol"]["tracking_study"] != "perceived_retry":
        raise ValueError("需要完整感知搜索对照")
    if any(short.sha256(Path(path)) != digest for path, digest in plan["hashes"].items()):
        raise ValueError("输入摘要变化")
    rows = full.by_index(report["episodes"])
    indices = plan["indices"]
    expected_indices = (list(range(300)) if plan["mode"] == "full" else sorted(paired.read(PANEL)["indices"]))
    if list(rows) != indices or indices != expected_indices or len(list((output / "units").glob(
            "task-*/completed.json"))) != len(indices):
        raise ValueError("任务身份或分母不一致")
    baseline = full.by_index(paired.read(BASELINE / "report.json")["episodes"])
    counts = Counter()
    for i, row in rows.items():
        unit, _ = verify_unit(output / "units" / f"task-{i}")
        search = row["mpc_search"]
        assert unit == row and row["meta"] == baseline[i]["meta"]
        assert 0 <= search.get("accepted", 0) <= search.get("attempted", 0) <= search["solves"] == row["steps"]
        counts.update(search)
    summary = full.outcome_report(baseline, list(rows.values()), indices)
    assert all(report[key] == value for key, value in summary.items())
    comparison = summary["comparison"]
    summary.update(status="passed", search_counts=counts,
                   screen_passed=comparison["baseline_collision"] - comparison["collision"] >= 6
                   and not comparison["lost"])
    atomic_write_json(output / "independent-review.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.audit:
        audit(args.output)
    else:
        run(args.output, args.resume, args.full)
