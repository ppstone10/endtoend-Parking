"""将经独立父任务验证的三轮风险头接入显式闭环对照。"""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from experiments import portfolio_continuation as replay
from experiments import portfolio_continuation_ranker as ranker
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_remaining as study
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.exploration_store import verify_unit
from training.reporting import atomic_write_json


class ContinuationSource(handoff.NominalPreviewSource):
    def __init__(self, *args, continuation_head, trigger_head=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.continuation_head = continuation_head
        self.trigger_head = trigger_head

    def next_trajectory(self, state):
        started = time.perf_counter_ns()
        original_capture = self.sensor_pipeline.capture_bev
        captured = []
        counts = self.counts.copy()
        previous = self.mpc._progress_traj if not self.used_previous else None

        def capture(*args):
            captured.append(original_capture(*args))
            return captured[-1]

        with patch.object(self.sensor_pipeline, "capture_bev", new=capture):
            chosen, _ = super().next_trajectory(state)
        bev, = captured
        arm, = self.counts - counts
        returns = short.occupied_in_world(bev, state)

        def describe(name, path):
            with patch.object(self.mpc, "nominal_preview", True):
                poses = replay.previous.preview_retained(self.mpc, state) if name == "previous" else (
                    short.preview_candidate(self.mpc, state, path))
            features = self._features(returns, poses, path)
            score = short.probabilities(*self.head, features[None])[0]
            return dict(features=features, score=score)

        options = [describe(arm, chosen)]
        chance = short.probabilities(*(self.trigger_head or self.continuation_head), ranker.feature_matrix(options))[0]
        if chance >= .65:
            paths = {arm: chosen}
            for name, model in zip(short.ARMS, self.predictors, strict=True):
                if name != arm:
                    paths[name] = short.predict_global(model, bev, state, self._goal)
            if previous is not None and arm != "previous":
                paths["previous"] = previous
            options.extend(describe(n, p) for n, p in tuple(paths.items())[1:])
            predictions = short.probabilities(*self.continuation_head, ranker.feature_matrix(options))
            selection = (ranker.choose(0, options, predictions) if self.trigger_head is None else
                         ranker.choose_with_benefit(0, options, predictions, chance))
            if selection:
                name, chosen = tuple(paths.items())[selection]
                self.counts[arm] -= 1
                if not self.counts[arm]:
                    del self.counts[arm]
                self.counts[name] += 1
                self.used_previous = name == "previous"
        self.call_ms[-1] = (time.perf_counter_ns() - started) / 1e6
        return chosen, self.call_ms[-1]


def panel():
    baseline = full.by_index(paired.read(replay.BASE / "report.json")["episodes"])
    _, previous = handoff.checked_panel()
    indices = sorted(set(previous) | {i for i, row in baseline.items() if row["collision"]})
    return baseline, indices


def run(output, fitted, resume, full_panel=False):
    qualification = paired.read(fitted / "report.json")
    if not qualification["qualified"]:
        raise ValueError("三轮风险头未通过独立父任务验证")
    head = short.load_head(fitted / "ranker.pt")
    trigger = short.load_head(fitted / "trigger.pt") if qualification.get("benefit_trigger") else None
    baseline, indices = panel()
    controls = [i for i in indices if baseline[i]["success"]]
    report_path = replay.BASE / "report.json"
    old_inputs = full.checked_inputs

    def identities():
        protocol, expected, replays, hashes = old_inputs()
        frozen = paired.read(replay.BASE / "plan.json")["hashes"]
        assert frozen | hashes == frozen
        assert all(short.sha256(Path(path)) == digest for path, digest in frozen.items() - hashes.items())
        extras = (report_path, replay.BASE / "plan.json", fitted / "ranker.pt", fitted / "report.json",
                  Path(__file__), Path(ranker.__file__), Path(replay.__file__))
        if trigger is not None:
            extras += (fitted / "trigger.pt",)
        return {**protocol, "tracking_study": "continuation_ranking"}, expected, replays, {
            **frozen, **{str(path.resolve()): short.sha256(path) for path in extras},
        }

    def source(*args, **kwargs):
        return ContinuationSource(*args, continuation_head=head, trigger_head=trigger, **kwargs)

    with (patch.multiple(study, OLD=report_path, SAFETY_CONTROLS=controls, ObservedSource=source),
          patch.object(full, "checked_inputs", identities),
          patch.object(short, "FutureReferenceMPC", handoff.NominalPreviewMPC)):
        study.run(output, "full" if full_panel else "screen", .65, .35, resume, 0)


def audit(output, screen=None):
    plan, report = paired.read(output / "plan.json"), paired.read(output / "report.json")
    baseline, challenge = panel()
    indices = list(range(300)) if plan["mode"] == "full" else challenge
    rows = report["episodes"]
    assert report["status"] == "completed" and indices == plan["indices"] == [r["meta"]["dataset_index"] for r in rows]
    assert all(short.sha256(Path(path)) == digest for path, digest in plan["hashes"].items())
    for i, row in zip(indices, rows, strict=True):
        assert row == verify_unit(output / "units" / f"task-{i}")[0] and row["meta"] == baseline[i]["meta"]
    summary = full.outcome_report(baseline, rows, indices)
    assert all(report[k] == v for k, v in summary.items())
    replayed = 0
    if screen is not None:
        screen_plan = paired.read(screen / "plan.json")
        assert screen_plan["hashes"] == plan["hashes"] and screen_plan["protocol"] == plan["protocol"]
        current = full.by_index(rows)
        prior = full.by_index(paired.read(screen / "report.json")["episodes"])
        assert list(prior) == challenge and all(all(r[k] == current[i][k] for k in full.OUTCOME_KEYS)
                                               for i, r in prior.items())
        replayed = len(prior)
    atomic_write_json(output / "independent-review.json", dict(status="passed", exact_screen_replays=replayed, **summary))
    print(summary["comparison"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.audit:
        audit(args.output, args.screen)
    elif args.fit is not None:
        run(args.output, args.fit, args.resume, args.full)
    else:
        parser.error("运行需要 --fit")
