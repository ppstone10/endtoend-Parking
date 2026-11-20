"""对照弱感知逼近信号的连续确认。"""

import argparse
from copy import copy, deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import portfolio_mpc_handoff as handoff
from experiments.future_reference_mpc import FutureReferenceMPC


ARM = "confirm_weak"


class ConfirmedRetryMPC(handoff.NominalPreviewMPC):
    """保留明显占据重叠的即时响应，弱风险的首次采用延后一控制周期。"""

    _weak_ready = False

    def reset(self):
        super().reset()
        self._weak_ready = False

    def _solve(self, initial, ref, state):
        if self.nominal_preview:
            return super()._solve(initial, ref, state)
        rng = self._rng.bit_generator.state
        previous_weak, self._weak_ready = self._weak_ready, False
        accepted = self.search_counts["accepted"]
        extension = super()._solve(initial, ref, state)
        if self.search_counts["accepted"] == accepted:
            return extension

        shadow = copy(self)
        shadow._rng = deepcopy(self._rng)
        shadow._rng.bit_generator.state = rng
        nominal = FutureReferenceMPC._solve(shadow, initial, ref, state)
        if self._gaps(state, nominal)[1:].min() <= 0.:
            return extension
        self._weak_ready = True
        if previous_weak:
            return extension
        self.search_counts["accepted"] -= 1
        self.search_counts["weak_held"] += 1
        return nominal


def run(output, resume, full_panel):
    existing_run = handoff.study.run

    def run_with_identity(*args):
        existing_inputs = handoff.full.checked_inputs

        def identify():
            protocol, expected, replays, hashes = existing_inputs()
            path = Path(__file__).resolve()
            return {**protocol, "tracking_study": ARM}, expected, replays, {
                **hashes, str(path): handoff.short.sha256(path),
            }

        with patch.object(handoff.full, "checked_inputs", identify):
            return existing_run(*args)

    with (patch.object(handoff, "NominalPreviewMPC", ConfirmedRetryMPC),
          patch.object(handoff.study, "run", run_with_identity)):
        handoff.run(output, "nominal_preview", resume, full_panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--screen", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.audit:
        with patch.object(handoff, "ARMS", (*handoff.ARMS, ARM)):
            handoff.audit(args.output, args.screen)
    else:
        run(args.output, args.resume, args.full)
