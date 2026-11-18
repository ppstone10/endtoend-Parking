"""对已归档配对结果只读重放，几何风险在回合结束后计算。"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
from unittest.mock import patch

import numpy as np
import torch

from controller import MPCController
from experiments import closed_loop_evaluation as evaluation
from experiments.component_capture import VerificationBudget
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.reference_event_probe import rollout_controls
from scripts.diagnose_reference_execution import window_risks, classify_contact
from scripts.preflight_spatial_encoding import sha256
from training.reporting import atomic_write_json


def capture_pair(baseline, output, indices, seconds=1200):
    if not indices or len(set(indices)) != len(indices) or len(indices) > 20 or not 0 < seconds <= 1800:
        raise ValueError("要求1～20个唯一索引和不超过1800秒的预算")
    output.mkdir(parents=True, exist_ok=False)
    budget = VerificationBudget(seconds)
    report = dict(status="running", indices=indices, rows=[], geometry_usage="post_episode_only")
    base_engine = evaluation.ClosedLoopEngine
    try:
        for arm in ("control", "repaired"):
            archived = json.loads((baseline / f"{arm}.json").read_text(encoding="utf-8"))
            protocol = archived["evaluation"]
            variant = protocol.get("controller_variant", "native")
            if variant not in {"native", "future"}:
                raise ValueError("不支持的归档控制器变体")
            controller = FutureReferenceMPC if variant == "future" else MPCController
            if protocol["safety_mode"] != "none" or protocol["control_seed"] != 0:
                raise ValueError("要求无干预原生seed0报告")
            expected = {r["meta"]["dataset_index"]: r for r in archived["episodes"]}
            if not set(indices) <= set(expected):
                raise ValueError("索引不在原报告中")

            class ObservedEngine(base_engine):
                def run(self, start, goal):
                    frames, solves, bevs = [], [], []
                    source = self.source
                    predict, capture, solve = source.next_trajectory, source.sensor_pipeline.capture_bev, self.mpc._solve

                    def capture_bev(*args):
                        budget.check()
                        bev = capture(*args)
                        bevs.append(bev.data.copy())
                        return bev

                    def next_trajectory(state):
                        traj, ms = predict(state)
                        frames.append(dict(step=len(solves), state=state.to_array(), points=traj.points.copy(), dt=traj.dt))
                        return traj, ms

                    def observe_solve(initial, window, state):
                        budget.check()
                        controls = solve(initial, window, state)
                        solves.append(dict(state=state.to_array().copy(), window=window.copy(), controls=controls.copy()))
                        return controls

                    source.next_trajectory = next_trajectory
                    source.sensor_pipeline.capture_bev = capture_bev
                    self.mpc._solve = observe_solve
                    try:
                        result = super().run(start, goal)
                    finally:
                        source.next_trajectory = predict
                        source.sensor_pipeline.capture_bev = capture
                        self.mpc._solve = solve
                    index = self.meta["dataset_index"]
                    old = expected[index]
                    if (any(getattr(result, key) != old[key] for key in ("success", "collision", "steps", "failure"))
                            or any(not np.isclose(getattr(result, key), old[key], atol=1e-8, rtol=0)
                                   for key in ("final_pos_err", "final_yaw_err"))):
                        raise ValueError(f"{arm}/{index}未复现归档，不作归因")
                    risks = []
                    states = np.asarray([s.to_array() for s in result.record.states])
                    for step, recorded in enumerate(solves):
                        state = start.__class__.from_array(recorded["state"])
                        rollout = rollout_controls(state, recorded["controls"], self.mpc.dt)
                        risk = window_risks(recorded["state"], recorded["window"], states[step], rollout, self.collision_checker)
                        risks.append(dict(step=step, **risk, kind=classify_contact(risk)))
                    row = dict(arm=arm, controller_variant=variant, index=index, matched=True, success=result.success,
                        collision=result.collision, failure=result.failure, steps=result.steps,
                        first_reference_risk=next((r for r in risks if r["reference_internal_blocked_index"] is not None or not r["connection_safe"]), None),
                        first_selected_control_risk=next((r for r in risks if r["mpc_rollout_blocked_index"] is not None), None),
                        final_risk=risks[-1])
                    arrays = dict(initial=start.to_array(), states=states,
                        commands=np.asarray([[c.v, c.omega] for c in result.record.cmds]),
                        windows=np.asarray([s["window"] for s in solves]),
                        controls=np.asarray([s["controls"] for s in solves]))
                    for j, frame in enumerate(frames):
                        arrays[f"reference_{j:03d}"] = frame["points"]
                        arrays[f"input_state_{j:03d}"] = frame["state"]
                        arrays[f"bev_{j:03d}"] = bevs[j]
                    np.savez_compressed(output / f"{arm}-{index}.npz", **arrays)
                    atomic_write_json(output / f"{arm}-{index}-risks.json", risks)
                    report["rows"].append(row)
                    atomic_write_json(output / "report.json", report)
                    print(arm, index, result.success, result.failure, row["final_risk"]["kind"], flush=True)
                    return result

            with patch.object(evaluation, "ClosedLoopEngine", ObservedEngine), patch.object(
                    evaluation, "select_evaluation_indices", return_value=indices), patch.object(
                    evaluation, "MPCController", controller):
                evaluation.run_dataset_network_evaluation(protocol["data"], protocol["checkpoint"],
                    samples=len(indices), selection="head", max_steps=protocol["max_steps"],
                    replan_every=protocol["replan_every"], control_seed=0, safety_mode="none")
        report["status"] = "completed"
        report["source_sha256"] = sha256(Path(__file__))
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        atomic_write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", type=int, nargs="+", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    capture_pair(args.baseline, args.output, args.indices)
