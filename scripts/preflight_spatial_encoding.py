"""纯感知位置编码A/B的有界预检；不启动正式训练或完整闭环。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from dataset import DatasetGenerator
from interfaces import BEVTensor, GoalPose, VehicleState
from model import build_model, variable_loss_fn
from training.checkpoint import load_model_checkpoint
from training.config import load_training_run_config
from training.data import prepare_batches, validate_model_dataset
from experiments.closed_loop_evaluation import run_dataset_network_evaluation


CONFIGS = {arm: ROOT / f'configs/training/net-v2-perception-{arm}.yaml'
           for arm in ('control', 'position')}


def validate_pair(configs):
    """拒绝A/B额外变量、GT目标替换或即时闭环选型。"""
    normalized = []
    for arm, encoding in (('control', 'none'), ('position', 'sine_2d')):
        config = configs[arm]
        model = config.model_config
        if config.model_name != 'net-v2' or model.get('spatial_encoding') != encoding:
            raise ValueError('A/B模型或spatial_encoding不符合契约')
        if model.get('target_channel') != 'image' or model.get('camera_projection') != 'per_view_v2':
            raise ValueError('A/B要求image/per_view_v2感知输入')
        if config.resume_from or config.initialize_from or config.closed_loop_selection is not None:
            raise ValueError('A/B必须冷启动且不启用闭环选型')
        if config.trainer.collision_loss_weight != 0 or model.get('stop_threshold') != .5:
            raise ValueError('A/B固定无额外安全损失及原生stop0.5')
        if config.trainer.patience < config.trainer.epochs:
            raise ValueError('A/B需固定相同训练轮数，不允许提前停止')
        payload = asdict(config)
        for key in ('source', 'output_dir'):
            payload.pop(key)
        payload['trainer'].pop('checkpoint_dir')
        payload['model_config'].pop('spatial_encoding')
        normalized.append(payload)
    if normalized[0] != normalized[1] or configs['control'].output_dir == configs['position'].output_dir:
        raise ValueError('A/B仅允许spatial_encoding和输出目录不同')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def preflight(output: Path):
    configs = {arm: load_training_run_config(path) for arm, path in CONFIGS.items()}
    validate_pair(configs)
    if output.exists() or any(c.output_dir.exists() for c in configs.values()):
        raise ValueError('预检报告或正式输出目录已存在，禁止覆盖；请选择新预检路径/审查已有正式任务')
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    data = {}
    sample_data = {}
    inputs = {}
    source_config = configs['control']
    for split, path in (('train', source_config.train_data), ('val', source_config.val_data)):
        archive = DatasetGenerator.load(path)
        meta = archive.get('bev_meta') or {}
        if meta.get('camera_projection') != 'per_view_v2' or archive.get('schema_version') != 2:
            raise ValueError('需要schema v2的per_view_v2实际感知归档')
        if meta.get('channels') != ['occupancy', 'height', 'density', 'target', 'vehicle']:
            raise ValueError('感知通道身份不匹配')
        for config in configs.values():
            validate_model_dataset(build_model(config.model_name, config.model_config), archive)
        lengths = np.asarray(archive['masks']).sum(axis=1)
        if not np.isfinite(lengths).all() or lengths.max() > source_config.model_config['max_horizon']:
            raise ValueError('样本有效轨迹超过预测时域')
        count = source_config.batch_size
        subset = dict(archive)
        for key in ('bevs', 'goals', 'states', 'trajs', 'masks'):
            subset[key] = archive[key][:count].copy()
        sample_data[split] = subset
        inputs[split] = dict(path=str(path), sha256=sha256(path), samples=len(lengths),
                             max_length=int(lengths.max()), bev_meta=meta)
        del archive
    if inputs['train']['bev_meta'] != inputs['val']['bev_meta']:
        raise ValueError('train/val感知空间或语义不一致')

    initial = None
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        for arm, config in configs.items():
            torch.manual_seed(config.trainer.seed)
            model = build_model(config.model_name, config.model_config)
            weights = {name: value.clone() for name, value in model.state_dict().items()}
            if initial is None:
                initial = weights
            elif initial.keys() != weights.keys() or any(not torch.equal(initial[k], weights[k]) for k in initial):
                raise ValueError('两臂初始化参数不一致')
            batch = prepare_batches(sample_data['train'], horizon=model.max_horizon,
                                    batch_size=config.batch_size)[0]
            optimizer = torch.optim.Adam(model.parameters(), lr=config.trainer.learning_rate)
            durations = []
            losses = []
            for _ in range(3):
                start = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                prediction = model.forward_with_stop(*batch[:3], teacher_points=batch[3])
                loss = variable_loss_fn(prediction.points, prediction.stop_logits, batch[3], batch[4],
                                        stop_weight=config.trainer.stop_loss_weight,
                                        balance_stop=False, stop_target_mode='cumulative')
                if not torch.isfinite(loss):
                    raise ValueError('真实输入训练出现非有限损失')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError('真实输入训练出现非有限梯度')
                optimizer.step()
                durations.append(time.perf_counter() - start)
                losses.append(float(loss.detach()))
            checkpoint = Path(temporary) / f'{arm}.pt'
            torch.save(dict(schema_version=1, model_name=config.model_name, model_config=config.model_config,
                            model_state=model.state_dict()), checkpoint)
            loaded = load_model_checkpoint(checkpoint)
            val_batch = prepare_batches(sample_data['val'], horizon=model.max_horizon,
                                        batch_size=config.batch_size)[0]
            start = time.perf_counter()
            with torch.no_grad():
                free = loaded.model.forward_with_stop(*val_batch[:3])
            inference = (time.perf_counter() - start) / len(val_batch[0])
            if not torch.isfinite(free.points).all() or not torch.isfinite(free.stop_logits).all():
                raise ValueError('自由推理出现非有限输出')
            meta = inputs['val']['bev_meta']
            start = time.perf_counter()
            traj = loaded.model.predict(
                BEVTensor(sample_data['val']['bevs'][0], meta['resolution'], tuple(meta['extent']),
                          meta['channels'], meta['camera_projection']),
                GoalPose(*val_batch[1][0].tolist()), VehicleState(0, 0, 0, *val_batch[2][0].tolist()))
            if not np.isfinite(traj.points).all() or not (1 <= traj.horizon <= model.max_horizon):
                raise ValueError('公开predict输出无效')
            predict_seconds = time.perf_counter() - start
            runtime_start = time.perf_counter()
            runtime = run_dataset_network_evaluation(
                config.val_data, checkpoint, samples=1, selection='head', max_steps=2,
                replan_every=10, control_seed=0, safety_mode='none')
            runtime_seconds = time.perf_counter() - runtime_start
            batches = math.ceil(inputs['train']['samples'] / config.batch_size)
            # 只含基本模仿+停止的短测；正式损失、验证、报告与硬件负载另留余量。
            data[arm] = dict(parameters=sum(p.numel() for p in model.parameters()),
                             train_step_seconds=durations, basic_losses=losses,
                             free_inference_seconds_per_sample=inference, predict_length=traj.horizon,
                             predict_seconds=predict_seconds,
                             runtime_smoke=dict(samples=1, max_steps=2, safety_mode='none',
                                                elapsed_seconds=runtime_seconds, overall=runtime['overall']),
                             epochs=config.trainer.epochs, updates=batches * config.trainer.epochs,
                             basic_training_hours=np.mean(durations[1:]) * batches * config.trainer.epochs / 3600)
    files = [ROOT / 'model/variants.py', ROOT / 'model/spatial_encoding.py',
             Path(__file__), ROOT / 'scripts/train_spatial_encoding.py', *CONFIGS.values()]
    for directory in ('model', 'training', 'runtime', 'controller', 'sensor2bev', 'dataset',
                      'interfaces', 'sim', 'metrics', 'planner'):
        files.extend(sorted((ROOT / directory).glob('*.py')))
    files.extend(sorted((ROOT / 'configs/vehicles').glob('*.json')))
    files.extend([ROOT / 'scripts/train_model.py', ROOT / 'scripts/run_closed_loop.py',
                  ROOT / 'experiments/closed_loop_evaluation.py'])
    report = dict(status='passed', qualification='software_preflight_only', torch_version=torch.__version__,
                  torch_threads=torch.get_num_threads(), inputs=inputs, arms=data,
                  code_sha256={str(p.relative_to(ROOT)): sha256(p) for p in files},
                  notes=['仅每臂3个基本损失更新，非完整Trainer基准、非质量收益',
                         '运行时使用感知image输入和原MPC；真值仅用于离线标签与判分',
                         '旧履带数据和理想状态/目标输入不提供轮式或真实定位结论'])
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = preflight(args.output.resolve())
    print(json.dumps(dict(status=result['status'], arms=result['arms']), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
