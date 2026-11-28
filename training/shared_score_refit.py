"""停止模型改变后重新标注候选，只拟合开发阶段选定的评分配置。"""

import argparse
from pathlib import Path

import torch

from experiments import shared_planner_ablation as ablation
from experiments.shared_score_study import train_arm
from model.shared_planner_scoring import scoring_model_from_coordinates,save_scoring_planner
from training.shared_planner_fit import checked_bank,validation
from training.reporting import atomic_write_json
from training.shared_planner_data import require_training_coverage


def run(output,bank,checkpoint,*,seconds=1800):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    plan,samples=checked_bank(bank,"score",checkpoint,require_coverage=False)
    try:require_training_coverage(samples,plan["head_names"],phase="score")
    except ValueError as exc:
        result=dict(status="completed",development_gate_passed=False,reason="coverage_insufficient",detail=str(exc))
        atomic_write_json(output/"report.json",result);return result
    payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if not payload["provenance"].get("coordinate_gate_passed"):raise ValueError("停止/轨迹开发门槛未过")
    fit=[i for i,s in enumerate(samples) if s["partition"]=="fit"]
    held=[i for i,s in enumerate(samples) if s["partition"]=="holdout"]
    baseline=validation(scoring_model_from_coordinates(checkpoint,"legacy"),samples,held,"score",4)
    files=[Path(__file__),Path("experiments/shared_score_study.py"),Path("model/shared_planner_scoring.py"),
        Path("training/shared_score_objective.py"),Path(bank)/"plan.json",Path(bank)/"report.json",Path(bank)/"independent-review.json",Path(checkpoint)]
    hashes=dict(plan["hashes"]);hashes.update({str(p.resolve()):ablation.short.sha256(p) for p in files})
    frozen=dict(schema="shared-score-refit-v1",hashes=hashes,checkpoint=str(Path(checkpoint).resolve()),
        pooling="native_prefix",rank_weight=1.,margin=.1,seed=20261122,epochs=6,batch_size=4,learning_rate=.001,seconds=seconds)
    atomic_write_json(output/"plan.json",frozen)
    budget=ablation.RunBudget(output,seconds)
    identities={p:(Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in hashes}
    class CheckedBudget:
        def check(self):
            budget.check()
            if any((Path(p).stat().st_size,Path(p).stat().st_mtime_ns)!=v for p,v in identities.items()):raise ValueError("评分重拟合输入变化")
    result=train_arm(checkpoint,samples,fit,held,pooling="native_prefix",rank_weight=1.,
        common_baseline=baseline,budget=CheckedBudget(),seed=20261122,epochs=6,batch_size=4)
    model=scoring_model_from_coordinates(checkpoint,"native_prefix");model.load_state_dict(result.pop("model_state"))
    provenance=dict(payload["provenance"],score_trained=True,score_gate_passed=False,
        score_development_gate_passed=result["development_gate_passed"],independent_score_gate_passed=False,
        closed_loop_qualified=False,trajectory_fingerprint=result["trajectory_fingerprint"],
        refit_plan_sha256=ablation.short.sha256(output/"plan.json"))
    save_scoring_planner(output/"candidate.pt",model,provenance=provenance)
    result.update(status="completed",baseline=baseline,candidate_sha256=ablation.short.sha256(output/"candidate.pt"),independent_acceptance_required=True)
    atomic_write_json(output/"report.json",result);budget.save();return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("output","bank","checkpoint"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--seconds",type=float,default=1800);a=p.parse_args();torch.set_num_threads(1)
    run(a.output,a.bank,a.checkpoint,seconds=a.seconds)


if __name__=="__main__":main()
