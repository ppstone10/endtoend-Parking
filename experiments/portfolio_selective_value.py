"""固定标签下的几何表示与三模型拒绝换轨对照。"""

import argparse
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataset import DatasetGenerator, build_task_components
from experiments import portfolio_continuation as replay
from experiments import portfolio_failure_attribution as attribution
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_preference as preference
from experiments import portfolio_preference_data as collection
from experiments import portfolio_previous_reference as previous
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest, reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from interfaces import VehicleState
from planner import RectangleFootprintCollisionChecker
from runtime import ClosedLoopEngine, TerminalChecker
from sim import DifferentialDriveModel, VehicleConfig
from training.reporting import atomic_write_json


LABELS = full.ROOT / "portfolio-preference-labels-20261119"
PANEL = full.ROOT / "portfolio-failure-attribution-20261119/plan.json"
SEEDS = (17, 29, 43)


def geometry_features(snapshot, path, arm, goal, vehicle):
    """仅用当前7米内BEV占据，按沿程分开车身左右/总间隙。"""
    points = short.occupied_in_world(snapshot.bev, snapshot.state)
    with patch.object(snapshot.mpc, "nominal_preview", True):
        poses = (previous.preview_retained(snapshot.mpc, snapshot.state) if arm == "previous"
                 else short.preview_candidate(snapshot.mpc, snapshot.state, path))
    values = [snapshot.state.v, snapshot.state.omega, min(len(points), 500) / 500.]
    for pose in poses[[0, 2, 5, 8, 10]]:
        delta = points - pose[:2]
        c, s = np.cos(pose[2]), np.sin(pose[2])
        x, y = delta[:, 0] * c + delta[:, 1] * s, -delta[:, 0] * s + delta[:, 1] * c
        along = np.abs(x) <= vehicle.length / 2 + .25
        left = y[along & (y >= 0)] - vehicle.width / 2
        right = -y[along & (y < 0)] - vehicle.width / 2
        values.extend([np.clip(left.min(initial=3.), -3, 3), np.clip(right.min(initial=3.), -3, 3)])
        yaw = pose[2] - goal.yaw
        dx, dy = pose[:2] - np.array([goal.x, goal.y])
        values.extend([np.clip(dx * np.cos(goal.yaw) + dy * np.sin(goal.yaw), -20, 20),
                       np.clip(-dx * np.sin(goal.yaw) + dy * np.cos(goal.yaw), -20, 20),
                       np.sin(yaw), np.cos(yaw)])
    return np.asarray(values, dtype=np.float32)


def describe_options(snapshot, models, head, goal, vehicle):
    paths, options = collection.candidate_options(snapshot, models, head, goal, vehicle)
    for option in options:
        option["geometry"] = geometry_features(snapshot, paths[option["arm"]], option["arm"], goal, vehicle).tolist()
    return paths, options


def execute(index, data, manifest, vehicle, models, head, protocol, budget, source_type, **extra):
    task = reconstruct_dataset_task(data["task_meta"][index], root_seed=int(manifest["seed"]), vehicle=vehicle)
    _, pipeline = build_task_components(task.task, vehicle, model_config=protocol["model_config"])
    mpc = handoff.NominalPreviewMPC(dt=.1, horizon=10, seed=protocol["control_seed"] + index, **vehicle.mpc_kwargs())
    source = source_type(pipeline, models, budget, mpc, head, vehicle, trigger=.65, gap=.35, capture=False, **extra)
    engine = ClosedLoopEngine(mpc=mpc, source=source, max_steps=protocol["max_steps"],
        vehicle_model=DifferentialDriveModel(**vehicle.vehicle_model_kwargs()),
        terminal=TerminalChecker(task.tol_pos, task.tol_yaw), env=task.task.scene.env,
        replan_every=protocol["replan_every"], **vehicle.collision_kwargs(),
        collision_checker=RectangleFootprintCollisionChecker(task.task.scene.env,
            vehicle_length=vehicle.length, vehicle_width=vehicle.width, collision_margin=0.,
            resolution=vehicle.collision_check_resolution))
    result = engine.run(VehicleState.from_array(data["states"][index]), task.goal)
    return result, source, mpc, task.goal


def enrich(archived, data, manifest, vehicle, models, head, protocol, budget):
    result, source, _, goal = execute(archived["index"], data, manifest, vehicle, models, head,
                                     protocol, budget, replay.RecordingSource)
    assert result.success == archived["success"]
    snapshots = {s.step: s for s in source.snapshots}
    frames = []
    for old in archived["frames"]:
        budget.check()
        snapshot = snapshots[old["step"]]
        paths, options = describe_options(snapshot, models, head, goal, vehicle)
        assert list(paths) == [c["arm"] for c in old["candidates"]]
        for option, label in zip(options, old["candidates"], strict=True):
            np.testing.assert_allclose(option["features"], label["features"], atol=1e-6, rtol=0)
            np.testing.assert_allclose(option["goal_features"], label["goal_features"], atol=1e-6, rtol=0)
            assert abs(option["score"] - label["score"]) < 1e-6
            option.update(success=label["success"], collision=label["collision"], failure=label["failure"])
        frames.append(dict(step=old["step"], selected=old["selected"], candidates=options))
    return dict(archived, frames=frames)


def features(options, enriched):
    base = preference.features(options)
    return np.concatenate((base, np.array([c["geometry"] for c in options], dtype=np.float32)), axis=1) if enriched else base


def fit_ensemble(tasks, enriched, budget):
    left, right, labels = [], [], []
    for task in tasks:
        for frame in task["frames"]:
            options = frame["candidates"]
            x = features(options, enriched)
            for j in preference.ranker.moving_alternatives(0, options):
                left.append(x[0]); right.append(x[j]); labels.append(preference.pair_label(options[0], options[j]))
    if set(labels) != {0, 1, 2}:
        raise ValueError("训练折缺改善/持平/损害类别")
    left, right = torch.tensor(np.stack(left)), torch.tensor(np.stack(right))
    combined = torch.cat((left, right))
    center, scale = combined.mean(0), combined.std(0, unbiased=False).clamp_min(1e-3)
    left, right = (left-center)/scale, (right-center)/scale
    target = torch.tensor(labels)
    heads = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = preference.PreferenceHead(len(center))
        optimizer = torch.optim.Adam(model.parameters(), lr=.005, weight_decay=.01)
        for epoch in range(220):
            if epoch % 20 == 0: budget.check()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(left, right), target)
            if not torch.isfinite(loss): raise ValueError("非有限训练损失")
            loss.backward(); optimizer.step()
        heads.append(model.eval())
    return heads, center, scale


def choose_consensus(probabilities, eligible):
    """所有模型均认可同一候选，低一致性时保留原策略。"""
    if not eligible: return 0, 0
    minimum_gain = probabilities[:, :, preference.GAIN].min(0)
    maximum_harm = probabilities[:, :, preference.HARM].max(0)
    best = int(np.argmax(minimum_gain))
    accepted = minimum_gain[best] >= .55 and maximum_harm[best] <= .15
    return eligible[best], eligible[best] if accepted else 0


@torch.no_grad()
def decide(head, options, enriched):
    eligible = preference.ranker.moving_alternatives(0, options)
    if not eligible: return 0, 0
    heads, center, scale = head
    x = (torch.tensor(features(options, enriched)) - center) / scale
    probabilities = np.stack([model(x[0], x[eligible]).softmax(-1).numpy() for model in heads])
    return choose_consensus(probabilities, eligible)


class SelectiveSource(handoff.NominalPreviewSource):
    def __init__(self, *args, value, **kwargs):
        super().__init__(*args, **kwargs)
        self.value = value
        self.intervention = None

    def next_trajectory(self, state):
        import time
        before = time.perf_counter()
        allowed = self.mpc._progress_traj is not None and not self.used_previous
        captured, counts = [], self.counts.copy()
        capture = self.sensor_pipeline.capture_bev
        def remember(*args):
            captured.append(capture(*args)); return captured[-1]
        with patch.object(self.sensor_pipeline, "capture_bev", new=remember):
            chosen, ms = super().next_trajectory(state)
        if self.intervention is None:
            arm, = self.counts - counts
            snapshot = replay.Snapshot(self.mpc.search_counts["solves"], state, self.mpc,
                self.sensor_pipeline, captured[0], arm, chosen, allowed)
            paths, options = describe_options(snapshot, self.predictors, self.head, self._goal, self.vehicle)
            _, selection = decide(self.value, options, True)
            if selection:
                name = options[selection]["arm"]
                self.counts[arm] -= 1
                if not self.counts[arm]: del self.counts[arm]
                self.counts[name] += 1
                self.used_previous = name == "previous"
                self.intervention = dict(step=snapshot.step, arm=name)
                chosen = paths[name]
        ms = (time.perf_counter()-before)*1000
        self.call_ms[-1] = ms
        return chosen, ms


def run(output, preflight=False):
    output.mkdir(parents=True, exist_ok=True)
    frozen = paired.read(replay.BASE / "plan.json")
    train_plan = paired.read(LABELS / "plan.json")
    tasks = paired.read(LABELS / "report.json")["tasks"]
    baseline = full.by_index(paired.read(replay.BASE / "report.json")["episodes"])
    assert not {t["task_id"] for t in tasks} & {r["meta"]["task_id"] for r in baseline.values()}
    assert all(verify_unit(LABELS / "units" / f"task-{t['index']}")[0] == t for t in tasks)
    hashes = {**frozen["hashes"], **train_plan["hashes"]}
    for path in (Path(__file__), LABELS/"report.json", LABELS/"plan.json", PANEL,
                 Path(preference.__file__), Path(collection.__file__), replay.BASE/"report.json"):
        hashes[str(path.resolve())] = short.sha256(path)
    plan = dict(hashes=hashes, budget_seconds=5400, seeds=list(SEEDS), train_indices=[t["index"] for t in tasks],
                protocol=frozen["protocol"], panel=paired.read(PANEL)["indices"], policy="one_extra_intervention")
    if (output/"plan.json").exists() and paired.read(output/"plan.json") != plan:
        raise ValueError("冻结计划变化")
    attribution.verify_hashes(hashes)
    atomic_write_json(output/"plan.json", plan)
    with exploration_lock(output):
        execution = output/"execution.json"
        used = paired.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = full.EvaluationBudget(5400, used, output)
        stamps = {name: (Path(name).stat().st_size, Path(name).stat().st_mtime_ns) for name in hashes}
        def verify():
            for name, stamp in stamps.items():
                stat = Path(name).stat()
                if (stat.st_size,stat.st_mtime_ns) != stamp: raise ValueError(f"输入变化：{name}")
        store = ExplorationStore(output, verify, budget)
        protocol = plan["protocol"]
        data, manifest = DatasetGenerator.load(replay.TRAIN), load_dataset_manifest(replay.TRAIN)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        _, models, head = collection.load_models(protocol)
        try:
            for task in (tasks[:3] if preflight else tasks):
                store.execute(f"train-{task['index']}", lambda _, t=task: enrich(t, data, manifest, vehicle,
                    models, head, protocol, budget))
            if preflight:
                atomic_write_json(output/"preflight.json", dict(status="passed", parents=3,
                    elapsed_seconds=budget.elapsed()))
                print("PREFLIGHT PASSED", flush=True)
                return
            enriched = [verify_unit(output/"units"/f"train-{t['index']}")[0] for t in tasks]
            atomic_write_json(output/"enriched.json", dict(status="completed", tasks=enriched))
            results = {False: [], True: []}
            for fold, held in enumerate(preference.folds_for(enriched)):
                held_ids = {t["task_id"] for t in held}
                training = [t for t in enriched if t["task_id"] not in held_ids]
                for rich in (False, True):
                    ensemble = fit_ensemble(training, rich, budget)
                    rows = preference.assess(held, lambda options: decide(ensemble, options, rich))
                    results[rich].extend(rows)
                print("FOLD", fold, {k:preference.summary(v) for k,v in results.items()}, flush=True)
            metrics = {"base": preference.summary(results[False]), "geometry": preference.summary(results[True])}
            old,new = metrics["base"],metrics["geometry"]
            qualified = new["first_recovered"] >= 3 and new["first_lost"] == 0 and new["first_recovered"] > old["first_recovered"]
            atomic_write_json(output/"fit.json", dict(status="completed", metrics=metrics,
                qualified=qualified, policies={str(k):v for k,v in results.items()}))
            if not qualified:
                atomic_write_json(output/"report.json", dict(status="rejected", stage="parent_cv", metrics=metrics,
                    reason="预声明父任务准入未过，未查看验证标签调阈值", elapsed_seconds=budget.elapsed()))
                print("REJECTED",metrics,flush=True)
                return
            ensemble = fit_ensemble(enriched, True, budget)
            torch.save(dict(weights=[m.state_dict() for m in ensemble[0]],center=ensemble[1],scale=ensemble[2]),output/"value.pt")
            valdata = DatasetGenerator.load(Path(protocol["data"]))
            valmanifest = load_dataset_manifest(Path(protocol["data"]))
            for index in plan["panel"]:
                def evaluate(_):
                    result,source,mpc,_ = execute(index,valdata,valmanifest,vehicle,models,head,protocol,budget,
                                                 SelectiveSource,value=ensemble)
                    row = {k:getattr(result,k) for k in ("success","collision","failure","steps","final_pos_err","final_yaw_err")}
                    row.update(meta=baseline[index]["meta"],portfolio_counts=dict(source.counts),
                        mpc_search=dict(mpc.search_counts),selection_ms=source.call_ms,intervention=source.intervention)
                    if source.intervention is None:
                        assert all(row[k] == baseline[index][k] for k in full.OUTCOME_KEYS)
                    return row
                store.execute(f"screen-{index}", evaluate)
            rows = [verify_unit(output/"units"/f"screen-{i}")[0] for i in plan["panel"]]
            result = full.outcome_report(baseline,rows,plan["panel"])
            atomic_write_json(output/"screen.json",dict(status="completed",episodes=rows,**result))
            atomic_write_json(output/"report.json",dict(status="completed",stage="screen",metrics=metrics,
                comparison=result["comparison"],elapsed_seconds=budget.elapsed(),promoted=False))
            print(result["comparison"],flush=True)
        finally:
            budget.save(); attribution.verify_hashes(hashes)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--preflight",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    run(args.output,args.preflight)
