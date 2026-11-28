"""只读分解无到达候选的查询；不把留出诊断变成在线修补或训练标签。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments import shared_planner_ablation as ablation
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.shared_planner_bank import engine_arguments, read_training_tasks
from experiments.shared_planner_labels import goal_prefix_label
from interfaces import Trajectory, VehicleState
from runtime import NetworkSource
from sim import VehicleConfig
from training.reporting import atomic_write_json
from training.shared_planner_fit import checked_bank


def explain_candidate(raw, native_length, state, goal, margin, terminal, *, reference_safe,
                      terminal_supported, evidence):
    full = Trajectory(np.asarray(raw), .2)
    native = Trajectory(full.points[:native_length], .2)
    prefix = goal_prefix_label(full, state, goal, margin, terminal)
    emitted_prefix = goal_prefix_label(native, state, goal, margin, terminal)
    world = NetworkSource._to_global(full.points, state)
    joint = [i for i, point in enumerate(world) if terminal.reached(VehicleState(*point), goal)]
    initially_safe = bool(margin.pose_free(state.x, state.y, state.yaw))
    reasons = []
    if not initially_safe:
        reasons.append("initial_margin_not_satisfied")
    if not terminal_supported and emitted_prefix is not None:
        reasons.append("native_stop_after_existing_safe_goal")
    if not terminal_supported and prefix is not None and prefix.horizon > native_length:
        reasons.append("native_stop_before_existing_safe_goal")
    if initially_safe and prefix is None:
        reasons.append("unsafe_prefix_to_goal" if joint else "no_joint_goal_in_full_decode")
    if reference_safe and terminal_supported and not evidence["success"]:
        reasons.append("qualified_reference_execution_failure")
    endpoint = VehicleState.from_array(evidence["states"][-1])
    return dict(native_length=int(native_length), decoded_length=full.horizon,
        initially_margin_safe=initially_safe, reference_safe=bool(reference_safe),
        native_terminal_supported=bool(terminal_supported),
        safe_goal_prefix_length=prefix.horizon if prefix is not None else None,
        safe_emitted_prefix_length=emitted_prefix.horizon if emitted_prefix is not None else None,
        joint_goal_point_count=len(joint), arrival=bool(evidence["success"]),
        collision=bool(evidence["collision"]), actual_margin_steps=int(evidence["margin_steps"]),
        final_pos_error=terminal.pos_err(endpoint, goal), final_yaw_error=terminal.yaw_err(endpoint, goal),
        reasons=reasons, corrected_prefix_mpc_execution="not_tested")


def run(output, bank, checkpoint, *, seconds=600):
    plan, samples = checked_bank(bank, "score", checkpoint)
    output = Path(output); output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output/"plan.json", dict(schema="shared-failure-analysis-v1", bank=str(Path(bank).resolve()),
        checkpoint=str(Path(checkpoint).resolve()), seconds=seconds,
        source_plan_sha256=ablation.short.sha256(Path(bank)/"plan.json"),
        code_sha256=ablation.short.sha256(Path(__file__)), scope="diagnostic_only_no_fit_or_online_repair"))
    budget = ablation.RunBudget(output, seconds)
    metadata, _, manifest = read_training_tasks()
    vehicle = VehicleConfig(**manifest["vehicle_model"])
    indices = dict(zip(plan["parent_ids"], plan["indices"], strict=True))
    selected = [s for s in samples if not s["outcomes"][:, 0].any()]
    rows = []
    for sample in selected:
        budget.check()
        task = reconstruct_dataset_task(metadata[indices[sample["parent_id"]]],
            root_seed=int(manifest["seed"]), vehicle=vehicle)
        args, margin = engine_arguments(task, vehicle)
        state = VehicleState.from_array(sample["world_state"])
        candidates = {}
        for i, name in enumerate(plan["head_names"]):
            budget.check()
            candidates[name] = explain_candidate(sample["student_points"][i], int(sample["mask"][i].sum()),
                state, task.goal, margin, args["terminal"], reference_safe=sample["reference_safe"][i],
                terminal_supported=sample["terminal_supported"][i], evidence=sample["evidence"][i])
        rows.append(dict(sample_id=sample["sample_id"], parent_id=sample["parent_id"],
            partition=sample["partition"], scene=sample["scene_name"], step=sample["step"], candidates=candidates))
        atomic_write_json(output/"progress.json", dict(completed=len(rows), count=len(selected)))
    summary = {}
    for partition in ("fit", "holdout"):
        subset = [r for r in rows if r["partition"] == partition]
        reasons = Counter(reason for r in subset for c in r["candidates"].values() for reason in c["reasons"])
        summary[partition] = dict(queries=len(subset), parents=len({r["parent_id"] for r in subset}),
            candidate_reasons=dict(reasons), query_reasons=dict(Counter(reason for r in subset for reason in
                {x for c in r["candidates"].values() for x in c["reasons"]})))
    result = dict(status="completed", scope="fixed-reference no-arrival queries; overlapping evidence, not causal attribution",
        summary=summary, queries=rows, no_holdout_used_for_fitting=True, no_online_repair=True)
    atomic_write_json(output/"report.json", result); budget.save()
    print(summary, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=600)
    args = parser.parse_args(); torch.set_num_threads(1)
    if not 0 < args.seconds <= 1800:
        parser.error("诊断最多1800秒")
    run(args.output, args.bank, args.checkpoint, seconds=args.seconds)


if __name__ == "__main__":
    main()
