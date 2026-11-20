"""固定两种接续机制，复用单变量对照的冻结面板。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import portfolio_mpc_handoff as handoff


ARM = "nominal_preview_horizon"


class JointHandoffMPC(handoff.NominalPreviewMPC, handoff.HorizonRetryMPC):
    """名义私有预演走原控制，实际求解沿用后段余量核验。"""


def run(output, resume, full_panel):
    existing_run = handoff.study.run

    def run_with_identity(*args):
        existing_inputs = handoff.full.checked_inputs

        def identity():
            protocol, expected, replays, hashes = existing_inputs()
            path = Path(__file__).resolve()
            return {**protocol, "tracking_study": ARM}, expected, replays, {
                **hashes, str(path): handoff.short.sha256(path),
            }

        with patch.object(handoff.full, "checked_inputs", identity):
            return existing_run(*args)

    with (patch.object(handoff, "NominalPreviewMPC", JointHandoffMPC),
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
