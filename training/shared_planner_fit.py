"""共享学生分阶段训练：合格神经坐标蒸馏，再拟合学生自身执行评分。"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch

from experiments import shared_planner_ablation as ablation
from experiments.exploration_store import ExplorationStore, exploration_lock
from experiments.shared_planner_bank import bank_samples
from model.shared_planner import CandidatePrediction, SharedNeuralPlanner, load_shared_planner, save_shared_planner
from training.reporting import atomic_write_json
from training.shared_planner_data import (batch_samples, configure_trainable, coordinate_loss,
    require_training_coverage, score_loss, trajectory_fingerprint)


def checked_bank(root, phase, checkpoint=None, *, require_coverage=True):
    root = Path(root)
    plan, samples = bank_samples(root)
    review = ablation.paired.read(root / "independent-review.json")
    if (review.get("status") != "verified" or review["plan_sha256"] != ablation.short.sha256(root / "plan.json")
            or review["report_sha256"] != ablation.short.sha256(root / "report.json")
            or plan["kind"] != ("teacher" if phase == "coordinates" else "student")):
        raise ValueError("银行未独立审核，或监督来源与训练阶段不一致")
    completed = {f"task-{index}": ablation.short.sha256(root / "units" / f"task-{index}" / "completed.json")
                 for index in plan["indices"]}
    if review.get("unit_completion_sha256") != completed:
        raise ValueError("银行审核后完成单元身份变化")
    for name, digest in plan["hashes"].items():
        if ablation.short.sha256(Path(name)) != digest:
            raise ValueError(f"训练银行冻结输入已变化：{name}")
    if phase == "score":
        if checkpoint is None:
            raise ValueError("评分训练需要经过坐标训练的学生")
        model = load_shared_planner(checkpoint)
        if (model.head_names != tuple(plan["head_names"])
                or trajectory_fingerprint(model) != plan["trajectory_fingerprint"]):
            raise ValueError("学生轨迹已变化，旧执行标签不能迁移到新轨迹")
    if require_coverage:
        require_training_coverage(samples, plan["head_names"], phase=phase)
    return plan, samples


def initial_model(plan, phase, checkpoint):
    if phase == "score":
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not payload["provenance"].get("coordinate_gate_passed"):
            raise ValueError("坐标阶段未过内部筛选，不启动正式评分训练")
        return load_shared_planner(checkpoint), payload["provenance"]
    model = SharedNeuralPlanner(head_names=plan["head_names"], **plan["protocol"]["model_config"])
    primary, teachers, _ = ablation.load_predictors(plan["protocol"], tuple(plan["head_names"]))
    teachers = [primary if name == "reflection" else teacher
                for name, teacher in zip(plan["head_names"], teachers, strict=True)]
    model.initialize_from_teachers(primary, teachers)
    return model, {}


def scoring_prediction(model, batch):
    """冻结轨迹阶段只用经重放审核的原查询缓存，不因batch数值差异替换候选。"""
    required = ("student_context", "student_points", "student_stop_logits")
    if any(name not in batch for name in required):
        raise ValueError("评分训练缺少已审核的学生上下文/候选缓存")
    points, stops = batch["student_points"], batch["student_stop_logits"]
    logits = model.score_candidates(batch["student_context"], points, stops)
    return CandidatePrediction(points, stops, logits)


@torch.no_grad()
def validation(model, samples, indices, phase, batch_size):
    model.eval()
    total, weight = 0., 0
    selected_arrivals = selected_collisions = oracle_arrivals = 0
    emitted_joint_supported = eligible_heads = 0
    by_scene = defaultdict(lambda: dict(queries=0, selected_arrivals=0, selected_collisions=0,
                                        emitted_joint_supported=0, eligible_heads=0))
    for offset in range(0, len(indices), batch_size):
        selected = indices[offset:offset + batch_size]
        batch = batch_samples(samples, selected)
        prediction = (scoring_prediction(model, batch) if phase == "score" else
                      model.forward_candidates(batch["bev"], batch["goal"], batch["state"]))
        loss = coordinate_loss(prediction, batch) if phase == "coordinates" else score_loss(prediction, batch)
        if not torch.isfinite(loss):
            raise ValueError("内部留出损失为非有限数值")
        total += float(loss) * len(selected)
        weight += len(selected)
        if phase == "score":
            row = torch.arange(len(selected))
            outcomes = batch["outcomes"][row, prediction.selected]
            selected_arrivals += int(outcomes[:, 0].sum())
            selected_collisions += int(outcomes[:, 1].sum())
            oracle_arrivals += int(batch["outcomes"][..., 0].max(dim=1).values.sum())
            for j, index in enumerate(selected):
                group = by_scene[samples[index].get("scene_name", "unspecified")]
                group["queries"] += 1
                group["selected_arrivals"] += int(outcomes[j, 0])
                group["selected_collisions"] += int(outcomes[j, 1])
        else:
            triggered = prediction.stop_logits.sigmoid() >= model.stop_threshold
            first = triggered.long().argmax(dim=-1)
            first = torch.where(triggered.any(dim=-1), first, torch.full_like(first, model.max_horizon - 1))
            last = prediction.points.gather(2, first[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
            delta = last - batch["goal"][:, None]
            position = delta[..., :2].norm(dim=-1)
            angle = torch.atan2(delta[..., 2].sin(), delta[..., 2].cos()).abs()
            supported = (position < batch["tolerance"][:, :1]) & (angle < batch["tolerance"][:, 1:2])
            eligible = batch["eligible"] > 0
            emitted_joint_supported += int((supported & eligible).sum())
            eligible_heads += int(eligible.sum())
            for j, index in enumerate(selected):
                group = by_scene[samples[index].get("scene_name", "unspecified")]
                group["queries"] += 1
                group["emitted_joint_supported"] += int((supported[j] & eligible[j]).sum())
                group["eligible_heads"] += int(eligible[j].sum())
    return dict(loss=total / max(1, weight), samples=weight,
                selected_arrivals=selected_arrivals, selected_collisions=selected_collisions,
                oracle_arrivals=oracle_arrivals, emitted_joint_supported=emitted_joint_supported,
                eligible_heads=eligible_heads, by_scene=dict(by_scene),
                metric_scope="fixed-candidate offline heldout labels; not receding closed-loop qualification")


def epoch_qualifies(value, initial, phase):
    if value["loss"] >= initial["loss"]:
        return False
    groups = [(value, initial)] + [(group, initial.get("by_scene", {}).get(scene, {}))
        for scene, group in value.get("by_scene", {}).items() if scene.startswith(("S4_", "S8_"))]
    for candidate, baseline in groups:
        if phase == "coordinates":
            minimum = baseline.get("emitted_joint_supported", 0)
            if candidate is not value and candidate.get("eligible_heads", 0):
                minimum = max(1, minimum)
            if candidate.get("emitted_joint_supported", 0) < minimum:
                return False
        elif (candidate["selected_arrivals"] < baseline.get("selected_arrivals", 0)
              or candidate["selected_collisions"] > baseline.get("selected_collisions", 0)):
            return False
    return True


def choose_epoch(history, initial, phase):
    qualified = [i for i, row in enumerate(history) if epoch_qualifies(row["validation"], initial, phase)]
    pool = qualified or list(range(len(history)))
    return min(pool, key=lambda i: history[i]["validation"]["loss"]), bool(qualified)


def fit(output, bank, *, phase, checkpoint=None, epochs=8, batch_size=4,
        learning_rate=1e-4, seed=20261122, seconds=10800, resume=False):
    if epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs/batch_size/learning_rate必须为正")
    plan, samples = checked_bank(bank, phase, checkpoint)
    torch.manual_seed(seed)
    model, previous_provenance = initial_model(plan, phase, checkpoint)
    fingerprint_before = trajectory_fingerprint(model)
    parameters = configure_trainable(model, phase)
    optimizer = torch.optim.Adam(parameters, lr=learning_rate)
    fit_indices = [i for i, sample in enumerate(samples) if sample["partition"] == "fit"]
    holdout_indices = [i for i, sample in enumerate(samples) if sample["partition"] == "holdout"]
    if phase == "coordinates":
        fit_indices = [i for i in fit_indices if samples[i]["eligible"].any()]
        holdout_indices = [i for i in holdout_indices if samples[i]["eligible"].any()]
    hashes = dict(plan["hashes"])
    inputs = [Path(__file__), Path(bank) / "plan.json", Path(bank) / "report.json",
              Path(bank) / "independent-review.json"]
    if checkpoint is not None:
        inputs.append(Path(checkpoint))
    hashes.update({str(path.resolve()): ablation.short.sha256(path) for path in inputs})
    run_plan = dict(schema="shared-planner-fit-v1", phase=phase, bank=str(Path(bank).resolve()),
        bank_plan_sha256=ablation.short.sha256(Path(bank) / "plan.json"), head_names=plan["head_names"],
        hashes=hashes, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
        seed=seed, seconds=seconds, model_config=model.model_config,
        checkpoint=str(Path(checkpoint).resolve()) if checkpoint else None,
        torch_version=str(torch.__version__), fit_parents=sorted({samples[i]["parent_id"] for i in fit_indices}),
        holdout_parents=sorted({samples[i]["parent_id"] for i in holdout_indices}))
    if set(run_plan["fit_parents"]) & set(run_plan["holdout_parents"]):
        raise ValueError("父任务泄漏")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        if (output / "plan.json").exists():
            if ablation.paired.read(output / "plan.json") != run_plan:
                raise ValueError("训练恢复计划不一致")
        else:
            atomic_write_json(output / "plan.json", run_plan)
        used = ablation.paired.read(output / "execution.json")["active_elapsed_seconds"] if resume else 0.
        budget = ablation.RunBudget(output, seconds, used)
        identity = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns) for name in hashes}

        def verify():
            if any((Path(name).stat().st_size, Path(name).stat().st_mtime_ns) != value
                   for name, value in identity.items()):
                raise ValueError("训练期间冻结输入变化")

        store = ExplorationStore(output, verify, budget)
        initial = validation(model, samples, holdout_indices, phase, batch_size)
        atomic_write_json(output / "initial-validation.json", initial)

        def one_epoch(epoch):
            model.train()
            order = np.random.default_rng(seed + epoch).permutation(fit_indices).tolist()
            teacher_ratio = max(0., 1. - epoch / max(1, epochs - 1)) if phase == "coordinates" else 0.
            total = steps = 0
            before = time.perf_counter()
            for offset in range(0, len(order), batch_size):
                budget.check()
                batch = batch_samples(samples, order[offset:offset + batch_size])
                generator = torch.Generator().manual_seed(seed + 100000 * epoch + offset)
                prediction = (scoring_prediction(model, batch) if phase == "score" else
                    model.forward_candidates(batch["bev"], batch["goal"], batch["state"],
                        teacher_points=batch["points"], teacher_forcing_ratio=teacher_ratio,
                        sampling_generator=generator))
                loss = coordinate_loss(prediction, batch) if phase == "coordinates" else score_loss(prediction, batch)
                if not torch.isfinite(loss):
                    raise ValueError("训练损失出现非有限数值")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach())
                steps += 1
                atomic_write_json(output / "progress.json", dict(epoch=epoch + 1, epochs=epochs,
                    batches=steps, batches_in_epoch=(len(order) + batch_size - 1) // batch_size,
                    loss=float(loss.detach()), gradient_norm=float(norm)))
            metrics = dict(epoch=epoch + 1, train_loss=total / steps,
                           teacher_forcing_ratio=teacher_ratio, elapsed_seconds=time.perf_counter() - before,
                           validation=validation(model, samples, holdout_indices, phase, batch_size))
            return dict(metrics=metrics, model_state=model.state_dict(), optimizer_state=optimizer.state_dict())

        history = []
        try:
            for epoch in range(epochs):
                payload, _ = store.execute(f"epoch-{epoch:03d}", lambda _, e=epoch: one_epoch(e))
                model.load_state_dict(payload["model_state"])
                optimizer.load_state_dict(payload["optimizer_state"])
                metrics = payload["metrics"]
                history.append(metrics)
                atomic_write_json(output / "history.json", history)
                print(phase, metrics, flush=True)
        except BaseException as exc:
            atomic_write_json(output / "report.json", dict(status="interrupted", phase=phase, error=str(exc),
                                                           completed_epochs=len(history)))
            budget.save()
            raise
        from experiments.exploration_store import verify_unit
        best_epoch, gate = choose_epoch(history, initial, phase)
        best_payload = output / "units" / f"epoch-{best_epoch:03d}"
        # 从已提交文件加载，避免state_dict引用被后续更新改写；选择约束事先固定。
        selected_payload = verify_unit(best_payload)[0]
        model.load_state_dict(selected_payload["model_state"])
        best = history[best_epoch]["validation"]
        if phase == "score":
            if trajectory_fingerprint(model) != fingerprint_before:
                raise ValueError("评分训练修改了共享/轨迹参数")
        provenance = dict(previous_provenance, purpose="shared-planner-research", trained=True,
            coordinates_trained=phase == "coordinates" or previous_provenance.get("coordinates_trained", False),
            coordinate_gate_passed=gate if phase == "coordinates" else previous_provenance.get("coordinate_gate_passed", False),
            score_trained=phase == "score", score_gate_passed=gate if phase == "score" else False,
            closed_loop_qualified=False, phase=phase, head_selection_pending=False,
            score_head_random=phase != "score", bank=str(Path(bank).resolve()),
            bank_plan_sha256=run_plan["bank_plan_sha256"], fit_plan_sha256=ablation.short.sha256(output / "plan.json"),
            trajectory_fingerprint=trajectory_fingerprint(model), best_epoch=best_epoch + 1)
        if not (output / "candidate.pt").exists():
            save_shared_planner(output / "candidate.pt", model, provenance=provenance)
        else:
            saved = load_shared_planner(output / "candidate.pt")
            if any(not torch.equal(value, saved.state_dict()[name]) for name, value in model.state_dict().items()):
                raise ValueError("已有导出权重与已完成训练不一致，拒绝覆盖")
        report = dict(status="completed", phase=phase, epochs=epochs, best_epoch=best_epoch + 1,
            initial_validation=initial, best_validation=best, internal_gate_passed=bool(gate),
            candidate=str((output / "candidate.pt").resolve()), elapsed_seconds=budget.elapsed(),
            candidate_sha256=ablation.short.sha256(output / "candidate.pt"), provenance=provenance)
        atomic_write_json(output / "report.json", report)
        budget.save()
        print(report, flush=True)
    return report


def smoke(bank):
    plan, samples = checked_bank(bank, "coordinates", require_coverage=False)
    selected = next((i for i, sample in enumerate(samples) if sample["eligible"].any()), None)
    if selected is None:
        raise ValueError("短检银行没有任何安全到达神经候选，不能进行坐标训练冒烟")
    torch.manual_seed(20261122)
    model, _ = initial_model(plan, "coordinates", None)
    parameters = configure_trainable(model, "coordinates")
    before = trajectory_fingerprint(model)
    optimizer = torch.optim.Adam(parameters, lr=1e-4)
    batch = batch_samples(samples, [selected])
    tick = time.perf_counter()
    prediction = model.forward_candidates(batch["bev"], batch["goal"], batch["state"],
        teacher_points=batch["points"], teacher_forcing_ratio=1.)
    loss = coordinate_loss(prediction, batch)
    if not torch.isfinite(loss):
        raise ValueError("真实单批训练损失非有限")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step()
    result = dict(status="passed_one_batch_only", seconds=time.perf_counter() - tick,
                  loss=float(loss.detach()), trajectory_parameters_changed=before != trajectory_fingerprint(model),
                  formal_training=False, checkpoint_exported=False)
    print(result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "smoke", "fit"))
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--phase", choices=("coordinates", "score"), default="coordinates")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seconds", type=float, default=10800)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "check":
        plan, samples = checked_bank(args.bank, args.phase, args.checkpoint)
        print(require_training_coverage(samples, plan["head_names"], phase=args.phase), flush=True)
    elif args.action == "smoke":
        smoke(args.bank)
    else:
        if args.output is None:
            parser.error("fit需要--output")
        fit(args.output, args.bank, phase=args.phase, checkpoint=args.checkpoint, epochs=args.epochs,
            batch_size=args.batch_size, learning_rate=args.learning_rate, seconds=args.seconds, resume=args.resume)


if __name__ == "__main__":
    main()
