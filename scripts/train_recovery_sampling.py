"""从已核验的配对入口运行恢复选样续训；无自动续跑或覆盖。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.preflight_spatial_encoding import sha256
from training.config import load_training_run_config
from training.reporting import atomic_write_json
from training.runner import run_training
from training.trainer import Trainer


CONFIGS = {arm: ROOT / f"configs/training/net-v2-recovery-sampling-{arm}.yaml"
           for arm in ("control", "repaired")}


def validate_pair(configs):
    left, right = (configs[arm] for arm in ("control", "repaired"))
    for key in ("model_name", "model_config", "val_data", "batch_size", "initialize_from", "resume_from"):
        if getattr(left, key) != getattr(right, key):
            raise ValueError("配对配置不一致：" + key)
    settings = [asdict(config.trainer) for config in (left, right)]
    for value in settings:
        value.pop("checkpoint_dir")
    if settings[0] != settings[1] or left.train_data == right.train_data or left.output_dir == right.output_dir:
        raise ValueError("两臂只能改变训练数据与独立输出目录")
    if left.initialize_from is None or left.resume_from is not None:
        raise ValueError("只允许同父模型的weights-only初始化")


def launch(arm, preflight_path):
    import torch
    torch.set_num_threads(1)
    report = json.loads(Path(preflight_path).read_text(encoding="utf-8"))
    if report.get("status") != "ready_for_user_training" or report.get("kind") != "recovery_sampling_ab_preflight":
        raise ValueError("预检尚未就绪")
    for item in report["files"].values():
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("预检身份改变：" + item["path"])
    configs = {name: load_training_run_config(path) for name, path in CONFIGS.items()}
    validate_pair(configs)
    required = {path.resolve() for path in CONFIGS.values()} | {Path(__file__).resolve()}
    for config in configs.values():
        required.update(path.resolve() for path in (config.train_data, config.val_data, config.initialize_from))
    if not required <= {Path(item["path"]).resolve() for item in report["files"].values()}:
        raise ValueError("预检未覆盖全部配置/数据/父模型/入口")
    config = configs[arm]
    if config.output_dir.exists():
        raise FileExistsError("拒绝覆盖已有训练；异常恢复须先复核产物")
    config.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(config.output_dir / "launch.json", dict(arm=arm, status="running",
        preflight=str(Path(preflight_path).resolve()), config=str(config.source),
        policy="weights_only_fixed_four_epochs_native_last_stop_05"))
    try:
        original_loss = Trainer._batch_loss

        def observe_loss(trainer, batch, **kwargs):
            losses = original_loss(trainer, batch, **kwargs)
            if kwargs["training"] and (kwargs["batch_index"]+1) % 100 == 0:
                print(f"{arm} epoch={kwargs['epoch']+1} batch={kwargs['batch_index']+1} loss={float(losses[0].detach()):.6f}", flush=True)
            return losses

        print(f"Starting {arm}: four fixed epochs, raw last.pt stop=0.5", flush=True)
        with patch.object(Trainer, "_batch_loss", observe_loss):
            result = run_training(config)
    except BaseException as exc:
        atomic_write_json(config.output_dir / "exit.json", dict(status="failed", error=str(exc)))
        raise
    atomic_write_json(config.output_dir / "exit.json", dict(status="completed", exit_code=0))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=CONFIGS, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    if Path(sys.executable).resolve() != Path(r"D:\conda\envs\endtoend-parking\python.exe").resolve():
        raise RuntimeError("必须使用endtoend-parking conda环境")
    print(json.dumps(launch(args.arm, args.preflight), ensure_ascii=False), flush=True)
