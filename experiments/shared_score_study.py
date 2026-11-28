"""在同一已审核学生候选上进行评分汇聚×训练目标四组对照。"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments import shared_planner_ablation as ablation
from experiments.exploration_store import ExplorationStore, exploration_lock
from model.shared_planner_scoring import scoring_model_from_coordinates, save_scoring_planner
from training.reporting import atomic_write_json
from training.shared_planner_data import batch_samples, configure_trainable, score_loss, trajectory_fingerprint
from training.shared_planner_fit import checked_bank, scoring_prediction, validation, epoch_qualifies
from training.shared_score_objective import candidate_ranking_loss


ARMS = (("legacy-bce", "legacy", 0.), ("prefix-bce", "native_prefix", 0.),
        ("legacy-rank", "legacy", 1.), ("prefix-rank", "native_prefix", 1.))


def development_qualifies(value, baseline):
    return epoch_qualifies(value, baseline, "score") and (
        value["selected_arrivals"] > baseline["selected_arrivals"] or
        value["selected_collisions"] < baseline["selected_collisions"])


def compare_baseline(history, original):
    if len(history) != len(original):
        raise ValueError("legacy基线轮次漂移")
    for left, right in zip(history, original, strict=True):
        a, b = left["validation"], right["validation"]
        if abs(a["loss"] - b["loss"]) > 1e-7 or any(a[k] != b[k] for k in (
                "selected_arrivals", "selected_collisions", "oracle_arrivals", "by_scene")):
            raise ValueError("legacy+BCE未复现原评分验证，停止解读消融")


def train_arm(checkpoint, samples, fit_indices, holdout_indices, *, pooling, rank_weight,
              common_baseline, budget, seed, epochs, batch_size):
    torch.manual_seed(seed)
    model = scoring_model_from_coordinates(checkpoint, pooling)
    identity = trajectory_fingerprint(model)
    parameters = configure_trainable(model, "score")
    optimizer = torch.optim.Adam(parameters, lr=1e-3)
    initial = validation(model, samples, holdout_indices, "score", batch_size)
    history, snapshots = [], []
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(fit_indices).tolist()
        total = 0.
        batches = 0
        for offset in range(0, len(order), batch_size):
            budget.check()
            batch = batch_samples(samples, order[offset:offset + batch_size])
            prediction = scoring_prediction(model, batch)
            loss = score_loss(prediction, batch)
            if rank_weight:
                loss = loss + rank_weight * candidate_ranking_loss(prediction, batch, margin=.1)
            if not torch.isfinite(loss):
                raise ValueError("评分消融损失非有限")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()); batches += 1
        metrics = dict(epoch=epoch + 1, train_loss=total / batches,
            validation=validation(model, samples, holdout_indices, "score", batch_size))
        history.append(metrics)
        snapshots.append(deepcopy(model.state_dict()))
        print(pooling, rank_weight, "epoch", epoch + 1, metrics["validation"]["selected_arrivals"],
              metrics["validation"]["selected_collisions"], flush=True)
    qualified = [i for i, row in enumerate(history) if development_qualifies(row["validation"], common_baseline)]
    candidates = qualified or list(range(epochs))
    # 晋级先看碰撞/到达；无合格epoch仅保存最低BCE研究权重，不晋级。
    best = (min(candidates, key=lambda i: (history[i]["validation"]["selected_collisions"],
            -history[i]["validation"]["selected_arrivals"], history[i]["validation"]["loss"])) if qualified else
            min(candidates, key=lambda i: history[i]["validation"]["loss"]))
    model.load_state_dict(snapshots[best])
    if trajectory_fingerprint(model) != identity:
        raise ValueError("评分对照改变了轨迹参数")
    return dict(history=history, initial_validation=initial, selected_validation=history[best]["validation"],
        best_epoch=best + 1, development_gate_passed=bool(qualified), model_state=model.state_dict(),
        trajectory_fingerprint=identity)


def run(output, bank, checkpoint, *, seconds=1800, resume=False):
    if not 0 < seconds <= 1800:
        raise ValueError("本缓存评分实验最多1800秒，不自动扩展成长任务")
    bank_plan, samples = checked_bank(bank, "score", checkpoint)
    original_root = Path(bank).parent
    original = ablation.paired.read(original_root / "score/history.json")
    fit_indices = [i for i, row in enumerate(samples) if row["partition"] == "fit"]
    holdout_indices = [i for i, row in enumerate(samples) if row["partition"] == "holdout"]
    baseline_model = scoring_model_from_coordinates(checkpoint, "legacy")
    baseline = validation(baseline_model, samples, holdout_indices, "score", 4)
    files = [Path(__file__), Path("model/shared_planner_scoring.py"),
        Path("training/shared_score_objective.py"), Path("training/shared_planner_fit.py"),
        Path(bank)/"plan.json", Path(bank)/"report.json", Path(bank)/"independent-review.json",
        Path(checkpoint), original_root/"score/history.json"]
    hashes = dict(bank_plan["hashes"])
    hashes.update({str(p.resolve()): ablation.short.sha256(p) for p in files})
    plan = dict(schema="shared-score-study-v1", bank=str(Path(bank).resolve()),
        checkpoint=str(Path(checkpoint).resolve()), hashes=hashes, epochs=6, batch_size=4,
        seed=20261122, learning_rate=.001, margin=.1, arms=list(ARMS), seconds=seconds,
        torch_version=str(torch.__version__), scope="development_only",
        selection="joint nonregression, strict top1 improvement, then collision/arrival/BCE",
        independent_acceptance_required=True)
    # JSON往返固定tuple/list身份，恢复时不产生伪漂移。
    import json
    plan = json.loads(json.dumps(plan))
    output = Path(output); output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        if (output/"plan.json").exists():
            if ablation.paired.read(output/"plan.json") != plan:
                raise ValueError("评分消融恢复身份变化")
        else:
            atomic_write_json(output/"plan.json", plan)
        used = ablation.paired.read(output/"execution.json")["active_elapsed_seconds"] if resume else 0.
        budget = ablation.RunBudget(output, seconds, used)
        identities = {n: (Path(n).stat().st_size, Path(n).stat().st_mtime_ns) for n in hashes}

        def verify():
            if any((Path(n).stat().st_size, Path(n).stat().st_mtime_ns) != value for n, value in identities.items()):
                raise ValueError("评分实验冻结输入被改写")

        store = ExplorationStore(output, verify, budget)
        reports = []
        try:
            for name, pooling, rank_weight in ARMS:
                payload, _ = store.execute(name, lambda _, p=pooling, w=rank_weight: train_arm(
                    checkpoint, samples, fit_indices, holdout_indices, pooling=p, rank_weight=w,
                    common_baseline=baseline, budget=budget, seed=20261122, epochs=6, batch_size=4))
                if name == "legacy-bce":
                    compare_baseline(payload["history"], original)
                model = scoring_model_from_coordinates(checkpoint, pooling)
                model.load_state_dict(payload["model_state"])
                destination = output/name/"candidate.pt"
                provenance = dict(purpose="shared-score-factorial", coordinates_trained=True,
                    coordinate_gate_passed=True, score_trained=True, score_gate_passed=False,
                    score_development_gate_passed=payload["development_gate_passed"],
                    independent_score_gate_passed=False, closed_loop_qualified=False,
                    trajectory_fingerprint=payload["trajectory_fingerprint"],
                    study_plan_sha256=ablation.short.sha256(output/"plan.json"), arm=name)
                if not destination.exists():
                    save_scoring_planner(destination, model, provenance=provenance)
                else:
                    saved = torch.load(destination, weights_only=True, map_location="cpu")
                    if saved["provenance"] != provenance or any(not torch.equal(v, saved["model_state"][k])
                            for k, v in model.state_dict().items()):
                        raise ValueError("已导出评分权重漂移")
                public = {k: v for k, v in payload.items() if k != "model_state"}
                public.update(arm=name, pooling=pooling, rank_weight=rank_weight,
                    candidate=str(destination.resolve()), candidate_sha256=ablation.short.sha256(destination))
                atomic_write_json(output/name/"report.json", public)
                reports.append(public)
                atomic_write_json(output/"progress.json", dict(completed=len(reports), count=4))
        except BaseException as exc:
            atomic_write_json(output/"report.json", dict(status="interrupted", error=str(exc), completed=len(reports)))
            budget.save(); raise
        qualified = [r for r in reports if r["development_gate_passed"]]
        chosen = min(qualified, key=lambda r: (r["selected_validation"]["selected_collisions"],
            -r["selected_validation"]["selected_arrivals"], r["selected_validation"]["loss"])) if qualified else None
        result = dict(status="completed", scope="development_only", baseline=baseline, arms=reports,
            selected_arm=chosen["arm"] if chosen else None, baseline_reproduced=True,
            independent_acceptance_required=True, elapsed_seconds=budget.elapsed())
        atomic_write_json(output/"report.json", result); budget.save()
        print({k:v for k,v in result.items() if k != "arms"}, flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); torch.set_num_threads(1)
    run(args.output, args.bank, args.checkpoint, seconds=args.seconds, resume=args.resume)


if __name__ == "__main__":
    main()
