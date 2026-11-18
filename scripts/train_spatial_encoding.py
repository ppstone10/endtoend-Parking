"""由用户执行的位置编码A/B长训练：核验预检身份、防覆盖及显式恢复。"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.preflight_spatial_encoding import CONFIGS, sha256, validate_pair
from training.config import load_training_run_config
from training.runner import run_training


def prepare_training(arm: str, report_path: Path, *, resume: bool = False):
    """所有身份检查在创建训练目录或执行优化前完成。"""
    configs = {name: load_training_run_config(path) for name, path in CONFIGS.items()}
    validate_pair(configs)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('status') != 'passed' or report.get('qualification') != 'software_preflight_only':
        raise ValueError('需要已通过的软件预检报告')
    manifest = report.get('code_sha256', {})
    required = ['model/variants.py', 'model/spatial_encoding.py',
                'scripts/preflight_spatial_encoding.py', 'scripts/train_spatial_encoding.py',
                *[str(p.relative_to(ROOT)).replace('\\', '/') for p in CONFIGS.values()]]
    normalized = {key.replace('\\', '/'): value for key, value in manifest.items()}
    if any(key not in normalized for key in required):
        raise ValueError('预检缺少模型/配置/训练入口身份')
    for relative, digest in manifest.items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or sha256(path) != digest:
            raise ValueError(f'预检后源码或配置变化：{relative}；先审查并重新预检')
    config = configs[arm]
    for split, path in (('train', config.train_data), ('val', config.val_data)):
        item = report['inputs'][split]
        if Path(item['path']).resolve() != path or sha256(path) != item['sha256']:
            raise ValueError(f'{split}数据与预检不一致')
    if report.get('torch_version') != torch.__version__:
        raise ValueError('PyTorch版本与预检不一致')
    if resume:
        checkpoint = config.output_dir / 'last.pt'
        if not checkpoint.is_file() or (config.output_dir / 'report.json').exists():
            raise ValueError('仅允许恢复已有last.pt且尚无完成报告的同一训练')
        config = replace(config, resume_from=checkpoint)
    elif config.output_dir.exists():
        raise ValueError('正式输出目录已存在，禁止覆盖；异常中断时显式--resume')
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=tuple(CONFIGS), required=True)
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = prepare_training(args.arm, args.preflight.resolve(), resume=args.resume)
    torch.set_num_threads(1)
    run_training(config)


if __name__ == '__main__':
    main()
