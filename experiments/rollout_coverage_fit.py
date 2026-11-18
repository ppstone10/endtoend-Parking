"""同初值、同重放与更新剂量的训练覆盖对照；不运行完整训练。"""
from __future__ import annotations

from dataclasses import asdict
import time

import numpy as np
import torch

from training.checkpoint import load_model_checkpoint
from training.data import prepare_batches
from training.reporting import atomic_write_json
from training.trainer import Trainer, TrainerConfig, TrainingHistory


def paired_update_plan(focus_count, replay_count, steps=120):
    if min(focus_count, replay_count, steps) <= 0:
        raise ValueError("样本数和步数必须为正")
    rng = np.random.default_rng(20261117)
    return np.column_stack((rng.integers(focus_count, size=steps),
                            rng.integers(replay_count, size=steps))).tolist()


def join_samples(focus, replay):
    if len(focus) != len(replay):
        raise ValueError("配对样本字段不一致")
    return tuple(torch.cat((a, b), dim=0) for a, b in zip(focus, replay))


def make_trainer(checkpoint, output):
    torch.manual_seed(20261117)
    loaded = load_model_checkpoint(checkpoint)
    original = torch.load(checkpoint, map_location="cpu", weights_only=False)
    settings = dict(original["trainer_config"])
    settings.update(epochs=1, learning_rate=1e-4, checkpoint_dir=str(output),
                    early_stopping_start_epoch=0, teacher_forcing_start=.2,
                    teacher_forcing_end=.2, teacher_forcing_decay_epochs=1)
    trainer = Trainer(loaded.model, TrainerConfig(**settings), model_name=loaded.model_name,
                      model_config=loaded.model_config)
    return trainer


def update(trainer, batch, step, budget):
    budget.check()
    trainer.model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    loss, _ = trainer._batch_loss(batch, training=True, epoch=20, batch_index=step)
    if not bool(torch.isfinite(loss)):
        raise ValueError("训练损失非有限")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), 1.)
    if not bool(torch.isfinite(norm)):
        raise ValueError("训练梯度非有限")
    trainer.optimizer.step()
    return float(loss.detach())


def run_paired_fit(checkpoint, focus, replay, output, budget, evaluation_seconds):
    batches = {arm: prepare_batches(data, horizon=320, batch_size=1) for arm, data in focus.items()}
    replay_batches = prepare_batches(replay, horizon=320, batch_size=1)
    plan = paired_update_plan(len(batches["control"]), len(replay_batches))
    if len(batches["coverage"]) != len(batches["control"]):
        raise ValueError("两臂重点样本分母不相等")
    atomic_write_json(output / "update-plan.json", plan)
    warmup = make_trainer(checkpoint, output / "discarded-warmup")
    started = time.perf_counter()
    for step, (f, r) in enumerate(plan[:3]):
        update(warmup, join_samples(batches["control"][f], replay_batches[r]), step, budget)
    per_update = (time.perf_counter()-started)/3
    del warmup
    estimate = per_update * len(plan) * 2 + evaluation_seconds * 2
    remaining = budget.seconds - (time.perf_counter()-budget.started)
    atomic_write_json(output / "cost-preflight.json", dict(seconds_per_update=per_update,
        estimated_remaining_seconds=estimate, remaining_budget_seconds=remaining,
        steps_per_arm=len(plan), warmup_updates_discarded=3))
    if estimate > remaining or estimate >= 3600:
        raise TimeoutError("短预检估算无法在本轮预算内完成，停止并交付计划")
    checkpoints = {}
    for arm in ("control", "coverage"):
        destination = output / arm
        destination.mkdir(exist_ok=False)
        trainer = make_trainer(checkpoint, destination)
        history = []
        atomic_write_json(destination / "recipe.json", asdict(trainer.config))
        for step, (f, r) in enumerate(plan):
            history.append(update(trainer, join_samples(batches[arm][f], replay_batches[r]), step, budget))
            if (step+1) % 20 == 0:
                atomic_write_json(destination / "losses.json", history)
                print(f"{arm} fit {step+1}/{len(plan)} loss={history[-1]:.6f}", flush=True)
            if step+1 in (40, 120):
                payload = trainer._checkpoint_payload(0, TrainingHistory())
                payload["experiment"] = dict(name="rollout_coverage_short_fit", arm=arm,
                    parent=str(checkpoint), updates=step+1, full_training=False, resumable=False)
                path = destination / f"step-{step+1}.pt"
                torch.save(payload, path)
                if step+1 == 120:
                    checkpoints[arm] = path
        del trainer
    return checkpoints
