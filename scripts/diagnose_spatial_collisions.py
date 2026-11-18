"""纯网络空间编码候选的有界碰撞归因入口。"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.spatial_collision_diagnosis import ARMS, run_diagnosis


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "runs/verification/spatial-encoding-closed-loop-full-20261117/position.json")
    parser.add_argument("--preflight", type=Path, default=ROOT / "runs/verification/spatial-encoding-preflight-20261114-final-v2/report.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--seconds", type=float, default=1200)
    args = parser.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    report = run_diagnosis(args.baseline, args.preflight, args.output,
                           indices=args.indices, seeds=args.seeds, arms=args.arms, seconds=args.seconds)
    print("COMPLETED", report["summaries"], flush=True)


if __name__ == "__main__":
    main()
