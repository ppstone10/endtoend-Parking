"""短训及配对闭环，单次最多900秒。"""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments import closed_loop_evaluation as evaluation
from experiments.component_capture import VerificationBudget
from experiments.future_reference_mpc import FutureReferenceMPC
from experiments.future_reference_study import compare_episodes
from experiments.kinematic_prefix_probe import parent_id
from experiments.kinematic_trajectory import project_prediction
from experiments.kinematic_trajectory_fit import (
    cache_examples, evaluate_paths, fit_decoder, select_training_indices, teacher_projection_error)
from scripts.preflight_spatial_encoding import sha256
from training.checkpoint import load_model_checkpoint
from training.data import validate_model_dataset
from training.reporting import atomic_write_json


PANEL = [0, 55, 121, 187, 192, 197, 198, 202, 206, 211, 223, 256, 265, 286,
         *range(289, 300)]
ARMS = {"positions": False, "kinematic_cold": True, "kinematic": True}


def evaluate_rolling(path, protocol, vehicle, arm, budget):
    """只替换实验网络发出的轨迹表示，沿用原数据集评测入口。"""
    output_projection = ARMS[arm]

    def load_experimental_model(checkpoint_path):
        loaded = load_model_checkpoint(checkpoint_path)
        forward = loaded.model.forward_with_stop

        def bounded_forward(*args, **kwargs):
            budget.check()
            predicted = forward(*args, **kwargs)
            if output_projection:
                return project_prediction(predicted, loaded.model.dt,
                                          (vehicle["max_v"], vehicle["max_omega"]))
            return predicted

        loaded.model.forward_with_stop = bounded_forward
        return loaded

    def progress(n, total, result):
        print(arm, "closed loop", n, total, result.meta["dataset_index"], result.success,
              result.failure, flush=True)

    with patch.object(evaluation, "select_evaluation_indices", return_value=PANEL), patch.object(
            evaluation, "MPCController", FutureReferenceMPC), patch.object(
            evaluation, "load_model_checkpoint", load_experimental_model):
        report = evaluation.run_dataset_network_evaluation(
            protocol["data"], path, samples=len(PANEL), selection="head",
            max_steps=protocol["max_steps"], replan_every=protocol["replan_every"],
            control_seed=protocol["control_seed"], progress=progress, safety_mode="none")
    report["evaluation"].update(controller_variant="future", readout=arm)
    return report


def save_decoder_model(parent, decoder, destination, arm, parent_sha, updates):
    # 该schema可恢复全部参数。kinematic积分仅通过本实验入口启用。
    state = dict(parent.model.state_dict())
    state.update({f"decoder.{key}": value for key, value in decoder.state_dict().items()})
    torch.save(dict(schema_version=1, model_name=parent.model_name, model_config=parent.model_config,
                    epoch=parent.epoch, model_state=state, experiment_readout=arm,
                    parent_sha256=parent_sha, updates=updates), destination)


def run_study(train_path, baseline_path, output, updates):
    if not 1 <= updates <= 240:
        raise ValueError("短测每臂限定1～240次解码器更新")
    old = json.loads(baseline_path.read_text(encoding="utf-8"))
    protocol = old["evaluation"]
    if (old["status"] != "completed" or protocol.get("controller_variant") != "future"
            or protocol["safety_mode"] != "none" or protocol["control_seed"] != 0
            or protocol["model_config"]["stop_threshold"] != .5):
        raise ValueError("需要正式父模型的完整无干预时间对齐归档")
    baseline = [row for row in old["episodes"] if row["meta"]["dataset_index"] in PANEL]
    compare_episodes(baseline, baseline, PANEL)
    output.mkdir(parents=True, exist_ok=False)
    budget = VerificationBudget(900)
    before = time.perf_counter()
    report = dict(status="running", panel=PANEL, updates=updates, budget_seconds=900,
                  protocol=protocol, open_loop={}, comparisons={}, models={})
    try:
        parent = load_model_checkpoint(protocol["checkpoint"])
        if parent.model_name != "net-v2" or parent.model_config != protocol["model_config"]:
            raise ValueError("父模型与归档配置不一致")
        val = DatasetGenerator.load(Path(protocol["data"]))
        train = DatasetGenerator.load(train_path)
        validate_model_dataset(parent.model, val)
        validate_model_dataset(parent.model, train)
        if not all(np.isclose(parent.model.dt, dt) for dt in
                   (.2, np.asarray(train["dt"]).item(), np.asarray(val["dt"]).item())):
            raise ValueError("动作积分与训练标签都需要0.2秒采样")
        vehicle = old["vehicle_model"]
        held = {parent_id(meta) for meta in val["task_meta"]}
        selected = select_training_indices(train["task_meta"], held)
        if not selected or any(parent_id(train["task_meta"][i]) in held for i in selected):
            raise ValueError("训练与验证父任务身份重叠或训练池为空")
        schedule = np.random.default_rng(20261118).integers(len(selected), size=(updates, 4))
        sources = [baseline_path, train_path, protocol["data"], protocol["checkpoint"],
                   __file__, "experiments/kinematic_trajectory.py", "experiments/kinematic_trajectory_fit.py",
                   "experiments/kinematic_prefix_probe.py", "experiments/closed_loop_evaluation.py",
                   "controller/mpc.py", "experiments/future_reference_mpc.py"]
        report.update(input_sha256={str(p): sha256(Path(p)) for p in sources},
                      train_indices=selected, schedule=schedule.tolist(), batch_size=4, parent_overlap=0)
        atomic_write_json(output / "plan.json", report)
        print("Caching frozen features", len(selected), len(PANEL), flush=True)
        fit_data = cache_examples(parent.model, train, selected, budget)
        val_examples = cache_examples(parent.model, val, PANEL, budget)
        metadata = [val["task_meta"][i] for i in PANEL]
        del train, val
        report["teacher_projection"] = teacher_projection_error(val_examples, parent.model.dt, vehicle)
        parent_sha = report["input_sha256"][protocol["checkpoint"]]
        report["open_loop"]["parent"] = evaluate_paths(
            parent.model, parent.model.decoder, val_examples, metadata, vehicle, budget, False)
        for arm, projected in ARMS.items():
            path = Path(protocol["checkpoint"])
            decoder = parent.model.decoder
            if arm != "kinematic_cold":
                decoder, losses = fit_decoder(parent.model, fit_data, schedule, vehicle, budget, projected)
                path = output / f"{arm}.pt"
                save_decoder_model(parent, decoder, path, arm, parent_sha, updates)
                atomic_write_json(output / f"{arm}-losses.json", losses)
            report["models"][arm] = {"path": str(path), "sha256": sha256(path)}
            report["open_loop"][arm] = evaluate_paths(
                parent.model, decoder, val_examples, metadata, vehicle, budget, projected)
            atomic_write_json(output / "report.json", report)
        for arm in ARMS:
            actual = evaluate_rolling(report["models"][arm]["path"], protocol, vehicle, arm, budget)
            atomic_write_json(output / f"{arm}.json", actual)
            report["comparisons"][arm] = compare_episodes(baseline, actual["episodes"], PANEL)
            atomic_write_json(output / "report.json", report)
        candidate = report["comparisons"]["kinematic"]
        positions = report["comparisons"]["positions"]
        total_gain = (candidate["success"] >= max(candidate["baseline_success"], positions["success"])
                      and candidate["collision"] < min(candidate["baseline_collision"], positions["collision"]))
        difficult_scenes_hold = all(
            scores["success"] >= max(scores["baseline_success"], positions["by_scene"][scene]["success"])
            for scene, scores in candidate["by_scene"].items() if scene.startswith(("S4_", "S6_", "S8_")))
        report.update(status="completed", expand=total_gain and difficult_scenes_hold)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.perf_counter() - before
        atomic_write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--updates", type=int, default=160)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run_study(args.train, args.baseline, args.output, args.updates)
