"""Measure the frozen shared parking network on identical CPU and CUDA inputs."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from interfaces import BEVConfig, BEVTensor, GoalPose, VehicleState
from model.cuda_graph import CudaGraphTrajectoryPredictor
from model.shared_planner import load_shared_planner
from training.shared_planner_data import batch_samples, configure_trainable, coordinate_loss
from training.shared_planner_fit import checked_bank


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def latency(operation, repeats: int, synchronize) -> dict:
    operation()
    synchronize()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        synchronize()
        times.append((perf_counter() - start) * 1000)
    return dict(count=len(times), p50_ms=median(times),
                p95_ms=float(np.percentile(times, 95)), samples_ms=times)


def measure(checkpoint, cpu_batch, device, *, train_repeats, predict_repeats, measure_graph):
    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    batch = {name: value.to(device) for name, value in cpu_batch.items()}
    model = load_shared_planner(checkpoint, device=device)
    with torch.no_grad():
        prediction = model.forward_candidates(
            batch["bev"][:1], batch["goal"][:1], batch["state"][:1])
        outputs = {name: getattr(prediction, name).cpu() for name in
                   ("points", "stop_logits", "outcome_logits", "selected")}
    config = BEVConfig()
    def observation(index):
        bev = BEVTensor(cpu_batch["bev"][index].numpy(), config.resolution, config.extent,
                        ["occupancy", "height", "density", "target", "vehicle"],
                        camera_projection=model.camera_projection)
        goal = GoalPose(*cpu_batch["goal"][index].tolist())
        state = VehicleState(0., 0., 0., *cpu_batch["state"][index].tolist())
        return bev, goal, state

    first = observation(0)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    inference = latency(lambda: model.predict(*first), predict_repeats, synchronize)
    if device.type == "cuda":
        inference["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20

    report = dict(inference=inference)
    if measure_graph:
        torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        predictor = CudaGraphTrajectoryPredictor(model, first[0].shape)
        synchronize()
        capture_ms = (perf_counter() - start) * 1000
        errors = []
        second = observation(1)
        if np.array_equal(first[0].data, second[0].data):
            raise ValueError("CUDA Graph parity needs two distinct BEV inputs")
        for inputs in (first, second, first):
            expected = model.predict(*inputs)
            actual = predictor.predict(*inputs)
            np.testing.assert_allclose(actual.points, expected.points, rtol=1e-5, atol=5e-5)
            errors.append(float(np.max(np.abs(actual.points - expected.points))))
        report["inference_cuda_graph"] = dict(
            **latency(lambda: predictor.predict(*first), predict_repeats, synchronize),
            capture_ms=capture_ms, parity_observations=len(errors),
            max_absolute_point_delta=max(errors),
            peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
        del predictor
        torch.cuda.empty_cache()

    parameters = configure_trainable(model, "coordinates")
    optimizer = torch.optim.Adam(parameters, lr=1e-4)
    model.train()
    losses = []

    def update():
        optimizer.zero_grad(set_to_none=True)
        prediction = model.forward_candidates(batch["bev"], batch["goal"], batch["state"],
            teacher_points=batch["points"], teacher_forcing_ratio=1.)
        loss = coordinate_loss(prediction, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.detach())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    training = latency(update, train_repeats, synchronize)
    values = torch.stack(losses).cpu()
    if not torch.isfinite(values).all():
        raise ValueError("Non-finite loss in device benchmark")
    training["losses_including_warmup"] = values.tolist()
    if device.type == "cuda":
        training["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
        training["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
    report["training"] = training
    return report, outputs


def run(bank, checkpoint, output, *, require_cuda, measure_graph, cpu_threads, train_repeats, predict_repeats):
    if output.exists():
        raise FileExistsError(output)
    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable in {torch.__version__} at {torch.__file__}")
    if not 2 <= train_repeats <= 20 or not 2 <= predict_repeats <= 120:
        raise ValueError("Use 2–20 training and 2–120 prediction repetitions")
    if cpu_threads < 1:
        raise ValueError("CPU thread count must be positive")
    torch.set_num_threads(cpu_threads)
    torch.set_float32_matmul_precision("highest")
    if require_cuda:
        torch.backends.cudnn.allow_tf32 = False
    _, samples = checked_bank(bank, "coordinates", require_coverage=False)
    eligible = [index for index, sample in enumerate(samples)
                if sample["partition"] == "fit" and sample["eligible"].any()]
    if len(eligible) < 4:
        raise ValueError("Need four eligible fit observations")
    indices = eligible[:4]
    batch = batch_samples(samples, indices)
    identity = sha256(checkpoint)
    report = dict(torch_version=str(torch.__version__), torch_location=str(torch.__file__),
        cuda_version=torch.version.cuda, cpu_threads=cpu_threads, precision="float32",
        teacher_forcing_ratio=1., batch_size=len(indices), bank=str(bank.resolve()),
        bank_report_sha256=sha256(bank / "report.json"), sample_indices=indices,
        checkpoint=str(checkpoint.resolve()), checkpoint_sha256=identity, devices={})
    settings = dict(train_repeats=train_repeats, predict_repeats=predict_repeats)
    report["devices"]["cpu"], expected = measure(
        checkpoint, batch, torch.device("cpu"), measure_graph=False, **settings)
    if require_cuda:
        free, total = torch.cuda.mem_get_info()
        report["cuda_device"] = dict(name=torch.cuda.get_device_name(),
                                     free_before_mib=free / 2**20, total_mib=total / 2**20)
        report["devices"]["cuda"], actual = measure(
            checkpoint, batch, torch.device("cuda:0"), measure_graph=measure_graph, **settings)
        report["cuda_parity"] = {}
        for name in ("points", "stop_logits", "outcome_logits"):
            torch.testing.assert_close(actual[name], expected[name], rtol=1e-4, atol=5e-4)
            report["cuda_parity"][f"{name}_max_absolute_delta"] = (
                actual[name] - expected[name]).abs().max().item()
        report["cuda_parity"]["same_selected_head"] = torch.equal(actual["selected"], expected["selected"])
    if sha256(checkpoint) != identity:
        raise RuntimeError("Frozen input checkpoint changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cuda", action="store_true", help="measure CUDA and compare to CPU")
    parser.add_argument("--cuda-graph", action="store_true", help="measure fixed-shape CUDA Graph inference")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--train-repeats", type=int, default=5)
    parser.add_argument("--predict-repeats", type=int, default=20)
    args = parser.parse_args()
    if args.cuda_graph and not args.cuda:
        parser.error("--cuda-graph requires --cuda")
    run(args.bank, args.checkpoint, args.output, require_cuda=args.cuda, measure_graph=args.cuda_graph,
        cpu_threads=args.cpu_threads, train_repeats=args.train_repeats, predict_repeats=args.predict_repeats)


if __name__ == "__main__":
    main()
