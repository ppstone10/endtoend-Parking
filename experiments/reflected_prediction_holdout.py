"""用原47之外的任务复核反射聚合，不根据候选结果选例。"""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import reflected_prediction_study as study
from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


def make_panel():
    earlier = set(study.read(study.PANEL)["evaluation"]["selected_indices"])
    archive = study.read(study.BASES[0])
    indices = []
    for scene in ("S3_", "S4_", "S6_"):
        for outcome in ("collision", "success"):
            pool = [row for row in archive["episodes"]
                    if row["meta"]["scene_name"].startswith(scene) and row[outcome]
                    and row["meta"]["dataset_index"] not in earlier]
            ranked = sorted(pool, key=lambda row: hashlib.sha256(
                ("reflection-holdout-v1|" + row["meta"]["task_id"]).encode()).hexdigest())
            if len(ranked) < 8:
                raise ValueError(f"场景 {scene} 的 {outcome} 不足8个")
            indices.extend(row["meta"]["dataset_index"] for row in ranked[:8])
    return dict(evaluation=dict(selected_indices=sorted(indices)), prior_panel_sha256=sha256(study.PANEL),
                baseline_sha256=sha256(study.BASES[0]), selector_sha256=sha256(Path(__file__)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    panel = make_panel()
    if args.panel.exists():
        if not args.resume or panel != study.read(args.panel):
            raise ValueError("留出清单已经存在或有漂移")
    else:
        atomic_write_json(args.panel, panel)
    torch.set_num_threads(1)
    with patch.object(study, "PANEL", args.panel):
        study.run(args.output, 0, 700, args.resume)
