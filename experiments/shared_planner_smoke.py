"""真实输入上的共享模型结构/成本短检；不训练、不提供闭环达标结论。"""

import argparse
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments import shared_planner_ablation as ablation
from interfaces import GoalPose, VehicleState
from model.shared_planner import SharedNeuralPlanner, load_shared_planner, save_shared_planner
from runtime import NetworkSource
from sim import VehicleConfig
from training.reporting import atomic_write_json


def smoke(output, repeats=5, selection=None):
    if not 2 <= repeats <= 20:
        raise ValueError("短检重复次数限定2..20")
    frozen, baseline, _ = ablation.checked_baseline()
    protocol = frozen["protocol"]
    data = DatasetGenerator.load(Path(protocol["data"]))
    manifest = load_dataset_manifest(Path(protocol["data"]))
    vehicle = VehicleConfig(**manifest["vehicle_model"])
    task = reconstruct_dataset_task(data["task_meta"][248], root_seed=int(manifest["seed"]), vehicle=vehicle)
    _, pipeline = ablation.sensor_components(task.task, vehicle, model_config=protocol["model_config"])
    state = VehicleState.from_array(data["states"][248])
    names = (tuple(ablation.pruning_review(selection)["approved_arm_names"])
             if selection is not None else ablation.ARM_NAMES)
    primary, predictors, teacher_size = ablation.load_predictors(protocol, names)
    torch.manual_seed(20261122)
    student = SharedNeuralPlanner(head_names=names, **protocol["model_config"]).eval()
    teachers = [primary if name == "reflection" else predictor
                for name, predictor in zip(names, predictors, strict=True)]
    student.initialize_from_teachers(primary, teachers)
    source = NetworkSource(pipeline, student)
    source.begin(state, task.goal)
    bev = pipeline.capture_bev(state.x, state.y, state.yaw)
    goal = GoalPose(*source._to_local_goal(state))
    tensors = (torch.as_tensor(bev.data)[None],
               torch.tensor([[goal.x, goal.y, goal.yaw]], dtype=torch.float32),
               torch.tensor([[state.v, state.omega]], dtype=torch.float32))
    count = 0

    def counted(_module, _args):
        nonlocal count
        count += 1

    hook = student.enc1.register_forward_pre_hook(counted)
    with torch.no_grad():
        prediction = student.forward_candidates(*tensors)
        serial = student.forward_candidates(*tensors, decode_mode="serial")
    hook.remove()
    # 上面有两次forward，用相同输入对照数学等价性；每次仍只有一次编码。
    if count != 2 or not all(torch.isfinite(value).all() for value in (
            prediction.points, prediction.stop_logits, prediction.outcome_logits)):
        raise ValueError("共享编码次数或有限数值检查失败")
    torch.testing.assert_close(prediction.points, serial.points, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(prediction.stop_logits, serial.stop_logits, atol=2e-5, rtol=1e-5)
    if not torch.equal(prediction.selected, serial.selected):
        raise ValueError("批处理改变了本观测的内部选头")
    for model in (*predictors, student):
        model.predict(bev, goal, state)
    teacher_ms, student_ms, serial_ms = [], [], []
    original_forward = student.forward_candidates

    def serial_forward(*args, **kwargs):
        return original_forward(*args, **kwargs, decode_mode="serial")

    for _ in range(repeats):
        before = time.perf_counter_ns()
        for model in predictors:
            model.predict(bev, goal, state)
        teacher_ms.append((time.perf_counter_ns() - before) / 1e6)
        before = time.perf_counter_ns()
        student.predict(bev, goal, state)
        student_ms.append((time.perf_counter_ns() - before) / 1e6)
        before = time.perf_counter_ns()
        with patch.object(student, "forward_candidates", serial_forward):
            student.predict(bev, goal, state)
        serial_ms.append((time.perf_counter_ns() - before) / 1e6)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    provenance = dict(purpose="architecture-smoke-only", trained=False, closed_loop_qualified=False,
                      head_selection_pending=True, score_head_random=True, seed=20261122,
                      baseline_task_id=baseline[248]["meta"]["task_id"],
                      observation_only_no_fit=True,
                      initialization="primary shared layers plus independent teacher GRUs; reflection starts as primary",
                      selection=str(Path(selection).resolve()) if selection else None,
                      source_hashes={str(Path(path).resolve()): ablation.short.sha256(Path(path)) for path in (
                          __file__, "model/shared_planner.py", "model/shared_decoder.py", "model/variants.py", protocol["checkpoint"],
                          *(ablation.short.MODELS[name] for name in names if name not in {"position", "reflection"}))})
    save_shared_planner(output / "untrained-student.pt", student, provenance=provenance)
    restored = load_shared_planner(output / "untrained-student.pt")
    with torch.no_grad():
        actual = restored.forward_candidates(*tensors)
    if not torch.equal(actual.points, prediction.points) or not torch.equal(actual.outcome_logits, prediction.outcome_logits):
        raise ValueError("实际权重检查点恢复不一致")
    parameters = sum(parameter.numel() for parameter in student.parameters())
    result = dict(status="passed_structure_only", provenance=provenance,
                  shared_encoder_calls=count // 2, head_names=list(names), candidate_shape=list(prediction.points.shape),
                  teacher_size=teacher_size, student_parameters=parameters,
                  student_weight_bytes=sum(p.numel() * p.element_size() for p in student.parameters()),
                  teacher_all_candidates_network_only=ablation.latency(teacher_ms),
                  student_network_and_internal_score=ablation.latency(student_ms),
                  student_serial_heads=ablation.latency(serial_ms),
                  batched_decoder_speedup=float(np.mean(serial_ms) / np.mean(student_ms)),
                  serial_batched_points_max_difference=float((prediction.points - serial.points).abs().max()),
                  all_candidate_network_speedup=float(np.mean(teacher_ms) / np.mean(student_ms)),
                  parameter_reduction=1. - parameters / teacher_size["trajectory_parameters"],
                  checkpoint_exact_roundtrip=True,
                  warning="仅一个观测的CPU微基准；旧组合按风险条件触发，实际闭环收益另测。学生未训练，不得部署。")
    atomic_write_json(output / "report.json", result)
    print({key: value for key, value in result.items() if key not in {"provenance", "teacher_size"}}, flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    smoke(args.output, args.repeats, args.selection)
