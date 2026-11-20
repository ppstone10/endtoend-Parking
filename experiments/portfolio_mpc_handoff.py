"""对照感知扩展搜索的后段余量和名义选轨预演。"""

import argparse
from collections import Counter
from copy import copy, deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from experiments import portfolio_mpc_retry as retry
from experiments import portfolio_remaining as study
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.exploration_store import verify_unit
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.reference_event_probe import rollout_controls
from training.reporting import atomic_write_json


BASELINE = full.ROOT / "portfolio-mpc-retry-full-20261118"
ARMS = ("horizon", "nominal_preview")


class HorizonRetryMPC(retry.PerceivedRetryMPC):
    """保留前段接受条件，再检查扩展动作在剩余时域是否牺牲余量。"""

    def _tail_gap(self, state, controls):
        poses = rollout_controls(state, controls, self.dt)[5:]
        tail = np.concatenate((poses[1:], (poses[1:] + poses[:-1]) * .5))
        delta = self.points[None] - tail[:, None, :2]
        c, s = np.cos(tail[:, 2, None]), np.sin(tail[:, 2, None])
        forward = np.abs(delta[..., 0] * c + delta[..., 1] * s) - self.half_extent[0]
        side = np.abs(-delta[..., 0] * s + delta[..., 1] * c) - self.half_extent[1]
        return float(np.maximum(forward, side).min())

    def _solve(self, initial, ref, state):
        initial_rng = self._rng.bit_generator.state
        accepted = self.search_counts["accepted"]
        extension = super()._solve(initial, ref, state)
        if accepted == self.search_counts["accepted"] or self.horizon <= 6:
            return extension
        extension_gap = self._tail_gap(state, extension)
        if extension_gap >= self.cell_radius - .02:
            return extension

        # Recreate only the common nominal solve, without advancing either live stream.
        shadow = copy(self)
        shadow._rng = deepcopy(self._rng)
        shadow._rng.bit_generator.state = initial_rng
        nominal = FutureReferenceMPC._solve(shadow, initial, ref, state)
        if extension_gap < self._tail_gap(state, nominal) - .02:
            self.search_counts["accepted"] -= 1
            self.search_counts["horizon_rejected"] += 1
            return nominal
        return extension


class NominalPreviewMPC(retry.PerceivedRetryMPC):
    """只让风险头的私有预演保持训练时的名义控制口径。"""

    nominal_preview = False

    def _solve(self, initial, ref, state):
        if self.nominal_preview:
            return FutureReferenceMPC._solve(self, initial, ref, state)
        return super()._solve(initial, ref, state)


class NominalPreviewSource(retry.ObservedRetrySource):
    def next_trajectory(self, state):
        with patch.object(self.mpc, "nominal_preview", True):
            return super().next_trajectory(state)


def checked_panel():
    previous = paired.read(BASELINE / "report.json")
    qualification = paired.read(BASELINE / "qualification.json")
    rows = full.by_index(previous["episodes"])
    indices = sorted(set(paired.read(retry.PANEL)["indices"]) | set(qualification["degraded_cases"]))
    if (not qualification["engineering_gate_passed"] or previous["outcomes"] != {"success": 281, "collision": 19}
            or len(indices) != 53 or sum(rows[i]["collision"] for i in indices) != 19):
        raise ValueError("基线或面板身份不一致")
    return rows, indices


def run(output, arm, resume, full_panel):
    baseline, indices = checked_panel()
    report_path = BASELINE / "report.json"
    controls = [i for i in indices if baseline[i]["success"]]
    old_inputs = full.checked_inputs
    old_evaluate = paired.evaluate_case
    controller = None
    controller_type, source_type = {
        "horizon": (HorizonRetryMPC, retry.ObservedRetrySource),
        "nominal_preview": (NominalPreviewMPC, NominalPreviewSource),
    }[arm]

    def identities():
        protocol, expected, replays, checked = old_inputs()
        frozen = paired.read(BASELINE / "plan.json")["hashes"]
        if frozen | checked != frozen:
            raise ValueError("冻结基线身份变化")
        for path, digest in frozen.items() - checked.items():
            if short.sha256(Path(path)) != digest:
                raise ValueError(f"冻结输入变化：{path}")
        extras = (BASELINE / "plan.json", report_path, BASELINE / "qualification.json", Path(__file__))
        return {**protocol, "tracking_study": arm}, expected, replays, {
            **frozen, **{str(path.resolve()): short.sha256(path) for path in extras},
        }

    def build_controller(**kwargs):
        nonlocal controller
        controller = controller_type(**kwargs)
        return controller

    def evaluate(*args, **kwargs):
        row = old_evaluate(*args, **kwargs)
        row["mpc_search"] = dict(controller.search_counts)
        return row

    with (patch.multiple(study, OLD=report_path, SAFETY_CONTROLS=controls, ObservedSource=source_type),
          patch.object(full, "checked_inputs", identities),
          patch.object(short, "FutureReferenceMPC", build_controller),
          patch.object(paired, "evaluate_case", evaluate)):
        study.run(output, "full" if full_panel else "screen", .65, .35, resume, 0)


def audit(output, screen=None):
    plan, report = paired.read(output / "plan.json"), paired.read(output / "report.json")
    if report["status"] != "completed" or plan["protocol"]["tracking_study"] not in ARMS:
        raise ValueError("需要已完成的接续对照")
    if any(short.sha256(Path(path)) != digest for path, digest in plan["hashes"].items()):
        raise ValueError("输入摘要变化")
    baseline, panel = checked_panel()
    indices = list(range(300)) if plan["mode"] == "full" else panel
    rows = full.by_index(report["episodes"])
    if indices != list(rows) or indices != plan["indices"] or len(list((output / "units").glob(
            "task-*/completed.json"))) != len(indices):
        raise ValueError("任务身份或分母变化")
    replayed = 0
    if screen is not None:
        previous_plan = paired.read(screen / "plan.json")
        shared = full.by_index(paired.read(screen / "report.json")["episodes"])
        assert previous_plan["hashes"] == plan["hashes"] and previous_plan["protocol"] == plan["protocol"]
        assert list(shared) == panel and all(all(row[key] == rows[i][key] for key in (
            *full.OUTCOME_KEYS, "mpc_search")) for i, row in shared.items())
        replayed = len(shared)
    counts = Counter()
    for i, row in rows.items():
        unit, _ = verify_unit(output / "units" / f"task-{i}")
        assert unit == row and row["meta"] == baseline[i]["meta"]
        search = row["mpc_search"]
        assert 0 <= search.get("accepted", 0) + search.get("horizon_rejected", 0) <= search.get(
            "attempted", 0) <= search["solves"] == row["steps"]
        counts.update(search)
    summary = full.outcome_report(baseline, list(rows.values()), indices)
    assert all(report[key] == value for key, value in summary.items())
    comparison = summary["comparison"]
    result = dict(status="passed", exact_screen_replays=replayed, frozen_files=len(plan["hashes"]),
                  elapsed_seconds=report["elapsed_seconds"], search_counts=counts, **summary,
                  passed_gate=comparison["baseline_collision"] - comparison["collision"] >= 3
                  and not comparison["lost"])
    atomic_write_json(output / "independent-review.json", result)
    print(result["comparison"], result["passed_gate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.audit:
        audit(args.output, args.screen)
    else:
        if args.arm is None:
            parser.error("运行对照需要 --arm")
        run(args.output, args.arm, args.resume, args.full)
