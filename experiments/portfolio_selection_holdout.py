"""在冻结的不重叠任务面板上复核学习选轨。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import portfolio_selection_study as study
from experiments.reflected_prediction_holdout import make_panel


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel", type=Path, required=True)
    cli.add_argument("--risk", type=Path, required=True)
    cli.add_argument("--training-data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if study.paired.read(args.panel) != make_panel():
        raise ValueError("选轨复核需要预先冻结且与47任务不重叠的面板")
    torch.set_num_threads(1)
    with patch.object(study.paired, "PANEL", args.panel):
        study.run(args.output, args.risk, args.training_data, 0, 700, args.resume)
