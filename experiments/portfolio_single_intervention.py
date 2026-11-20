"""限制每回合一次额外换轨，覆盖装载面全部成功回归。"""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from dataset import DatasetGenerator
from experiments import portfolio_continuation as replay
from experiments import portfolio_continuation_screen as screen
from experiments import portfolio_mpc_handoff as handoff
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from sim import VehicleConfig
from training.reporting import atomic_write_json


TRIAL = full.ROOT / "portfolio-continuation-benefit-full-20261119"
FIT = full.ROOT / "portfolio-continuation-fit-benefit-20261119"


class SingleInterventionSource(screen.ContinuationSource):
    """消费第一次额外动作后，余下回合只用冻结策略。"""

    intervention_step = None

    def begin(self, start, goal):
        self.intervention_step = None
        super().begin(start, goal)

    def next_trajectory(self, state):
        nominal = handoff.NominalPreviewSource.next_trajectory
        if self.intervention_step is not None:
            return nominal(self, state)
        original = []

        def remember(source, current):
            path, ms = nominal(source, current)
            original.append(path)
            return path, ms

        with patch.object(handoff.NominalPreviewSource, "next_trajectory", new=remember):
            chosen, ms = super().next_trajectory(state)
        baseline, = original
        if chosen is not baseline:
            self.intervention_step = self.mpc.search_counts["solves"]
        return chosen, ms


def panel():
    baseline, initial = screen.panel()
    trial = paired.read(TRIAL / "report.json")
    controls = {i for i, row in baseline.items() if row["meta"]["scene_name"] in (
        "S6_loading_face", "S8_weigh_station")}
    indices = sorted(set(initial) | controls | set(trial["comparison"]["lost"]))
    assert len(baseline) == 300 and all(i in indices for i in controls)
    return baseline, indices


def run(output, resume, outcome_fit=None):
    previous = paired.read(TRIAL / "plan.json")
    baseline, indices = panel()
    frozen = dict(previous["hashes"])
    for p in (TRIAL / "plan.json", TRIAL / "report.json", Path(__file__)):
        frozen[str(p.resolve())] = short.sha256(p)
    if outcome_fit:
        from experiments import portfolio_arrival_value as arrival

        if not paired.read(outcome_fit / "report.json")["qualified"]:
            raise ValueError("完整到达监督未通过独立任务验证")
        extra = dict(arrival_head=short.load_head(outcome_fit / "arrival.pt"),
                     benefit_head=short.load_head(outcome_fit / "benefit.pt"))
        source_type = arrival.ArrivalSource
        for p in (outcome_fit / "report.json", outcome_fit / "arrival.pt", outcome_fit / "benefit.pt", Path(arrival.__file__)):
            frozen[str(p.resolve())] = short.sha256(p)
    else:
        extra = dict(continuation_head=short.load_head(FIT / "ranker.pt"), trigger_head=short.load_head(FIT / "trigger.pt"))
        source_type = SingleInterventionSource
    plan = dict(indices=indices, hashes=frozen, protocol=previous["protocol"], method=source_type.__name__, budget=1050)
    output.mkdir(parents=True, exist_ok=resume)
    with exploration_lock(output):
        plan_path = output / "plan.json"
        if plan_path.exists() and paired.read(plan_path) != plan:
            raise ValueError("面板恢复计划变化")
        assert all(short.sha256(Path(path)) == value for path, value in frozen.items())
        if not plan_path.exists():
            atomic_write_json(plan_path, plan)
        execution = output / "execution.json"
        used = paired.read(execution)["active_elapsed_seconds"] if execution.exists() else 0.
        budget = full.EvaluationBudget(plan["budget"], used, output)
        store = ExplorationStore(output, lambda: None, budget)
        protocol = plan["protocol"]
        path = Path(protocol["data"])
        data, manifest = DatasetGenerator.load(path), load_dataset_manifest(path)
        vehicle = VehicleConfig(**manifest["vehicle_model"])
        parent = short.load_model_checkpoint(protocol["checkpoint"]).model
        models = {"position": parent, "reflection": short.ReflectedPredictor(parent)}
        models.update({name: short.load_model_checkpoint(short.MODELS[name]).model for name in short.ARMS if name not in models})
        predictors, head = [models[name] for name in short.ARMS], short.load_head(full.HEAD)

        def evaluate(index):
            mpc = source = None

            def controller(**kwargs):
                nonlocal mpc
                mpc = handoff.NominalPreviewMPC(**kwargs)
                return mpc

            def planner(pipeline, _model, current_budget):
                nonlocal source
                source = source_type(pipeline, predictors, current_budget, mpc, head, vehicle,
                                     trigger=.65, gap=.35, capture=False, **extra)
                return source

            with patch.multiple(paired, FutureReferenceMPC=controller, BudgetedSource=planner):
                row = paired.evaluate_case(index, data, manifest, vehicle, parent, protocol, baseline[index], budget)
            row.update(portfolio_counts=dict(source.counts), selection_ms=source.call_ms,
                       intervention_step=source.intervention_step)
            if row["intervention_step"] is None:
                assert all(row[key] == baseline[index][key] for key in full.OUTCOME_KEYS)
            return row

        for index in indices:
            row, _ = store.execute(f"task-{index}", lambda _: evaluate(index))
            print(index, row["failure"] or "success", row["intervention_step"], flush=True)
        rows = [verify_unit(output / "units" / f"task-{i}")[0] for i in indices]
        assert all(short.sha256(Path(path)) == value for path, value in frozen.items())
        result = full.outcome_report(baseline, rows, indices)
        atomic_write_json(output / "report.json", dict(status="completed", elapsed_seconds=budget.elapsed(),
                                                      episodes=rows, **result))
        budget.save()
        print(result["comparison"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--outcome-fit", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.resume, args.outcome_fit)
