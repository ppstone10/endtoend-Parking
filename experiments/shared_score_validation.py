"""未参与学生调参的父任务评分验收，及独立版本模型的完整闭环入口。"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from experiments import shared_planner_ablation as ablation
from experiments import shared_planner_evaluation as evaluation
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore,exploration_lock,verify_unit
from experiments.shared_planner_bank import (bank_samples,read_training_tasks,protocol_and_forbidden,
    collect_task,engine_arguments)
from experiments.shared_planner_execution import student_candidates,local_goal
from interfaces import VehicleState,ControlCmd,BEVTensor,Trajectory
from model.shared_planner import load_shared_planner
from model.shared_planner_scoring import load_scoring_planner,save_scoring_planner
from runtime import NetworkSource
from sim import VehicleConfig,DifferentialDriveModel
from training.reporting import atomic_write_json
from training.shared_planner_data import trajectory_fingerprint,validate_sample,parent_partition
from training.shared_planner_fit import validation,epoch_qualifies


SCHEMA="shared-independent-score-bank-v1"


def fresh_panel(source_bank,per_scene=3):
    old=ablation.paired.read(Path(source_bank)/"plan.json");blocked=set(old["parent_ids"])
    metadata,_,_=read_training_tasks();groups={}
    for i,row in enumerate(metadata):
        if "recovery" in row or row["task_id"] in blocked or parent_partition(row["task_id"])!="holdout":continue
        groups.setdefault(row["scene_name"],[]).append(i)
    indices=[];pilots=[]
    for scene,values in sorted(groups.items()):
        ranked=sorted(values,key=lambda i:hashlib.sha256(("shared-independent-v1|"+metadata[i]["task_id"]).encode()).hexdigest())
        if len(ranked)<per_scene+1:raise ValueError(f"{scene}独立父任务不足{per_scene+1}")
        indices.extend(ranked[:per_scene])
        if scene.startswith(("S4_","S8_")):pilots.append(ranked[per_scene])
    if len(groups)!=7:raise ValueError("独立验证必须覆盖7场景")
    return dict(indices=sorted(indices),parent_ids=[metadata[i]["task_id"] for i in sorted(indices)],
        per_scene=per_scene,scene_count=7,pilot_indices=sorted(pilots),blocked_ids=sorted(blocked))


def collect(output,source_bank,coordinates,policy,*,seconds=3600,resume=False,preflight=False):
    panel=fresh_panel(source_bank)
    chosen=panel["pilot_indices"] if preflight else panel["indices"]
    if preflight and seconds>180:raise ValueError("独立入口预检最多180秒")
    old=ablation.paired.read(Path(source_bank)/"plan.json")
    model=load_scoring_planner(policy);base=load_shared_planner(coordinates)
    if trajectory_fingerprint(model)!=trajectory_fingerprint(base):raise ValueError("验证策略与候选坐标模型不一致")
    provenance=torch.load(policy,map_location="cpu",weights_only=True)["provenance"]
    if not preflight and not provenance.get("score_development_gate_passed"):raise ValueError("评分开发门槛未过")
    metadata,starts,manifest=read_training_tasks();protocol,forbidden=protocol_and_forbidden()
    files=[Path(__file__),Path("model/shared_planner_scoring.py"),Path("experiments/shared_planner_evaluation.py"),Path(coordinates),Path(policy),
        Path(source_bank)/"plan.json",Path(source_bank)/"report.json",Path(source_bank)/"independent-review.json"]
    hashes=dict(old["hashes"]);hashes.update({str(p.resolve()):ablation.short.sha256(p) for p in files})
    for path,digest in hashes.items():
        if ablation.short.sha256(Path(path))!=digest:raise ValueError(f"独立采集来源变化：{path}")
    plan=dict(schema=SCHEMA,scope="independent_validation",preflight=preflight,indices=chosen,
        parent_ids=[metadata[i]["task_id"] for i in chosen],blocked_ids=panel["blocked_ids"],
        forbidden_ids=forbidden,protocol=protocol,head_names=list(model.head_names),hashes=hashes,seconds=seconds,
        coordinates=str(Path(coordinates).resolve()),policy=str(Path(policy).resolve()),
        trajectory_fingerprint=trajectory_fingerprint(model),torch_version=str(torch.__version__))
    output=Path(output);output.mkdir(parents=True,exist_ok=resume)
    with exploration_lock(output):
        if (output/"plan.json").exists():
            if ablation.paired.read(output/"plan.json")!=plan:raise ValueError("独立验证恢复身份变化")
        else:atomic_write_json(output/"plan.json",plan)
        budget=ablation.RunBudget(output,seconds,ablation.paired.read(output/"execution.json")["active_elapsed_seconds"] if resume else 0.)
        identities={p:(Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in hashes}
        def verify():
            if any((Path(p).stat().st_size,Path(p).stat().st_mtime_ns)!=v for p,v in identities.items()):raise ValueError("独立验证输入变化")
        store=ExplorationStore(output,verify,budget);vehicle=VehicleConfig(**manifest["vehicle_model"]);rows=[]
        for i in chosen:
            row,_=store.execute(f"task-{i}",lambda _,index=i:collect_task(index,metadata,starts,manifest,protocol,
                model.head_names,None,model,None,vehicle,budget,"student","native"))
            rows.append(row);atomic_write_json(output/"progress.json",dict(completed=len(rows),count=len(chosen)))
        samples=[s for r in rows for s in r["samples"]]
        result=dict(status="completed",parents=len(rows),queries=len(samples),sample_ids=[s["sample_id"] for s in samples],
            scope="independent_validation",preflight=preflight)
        if not (output/"report.json").exists():atomic_write_json(output/"report.json",result)
        elif ablation.paired.read(output/"report.json")!=result:raise ValueError("独立完成报告不同")
        budget.save();return result


def read_independent(output):
    output=Path(output);plan=ablation.paired.read(output/"plan.json");report=ablation.paired.read(output/"report.json")
    if plan["schema"]!=SCHEMA or plan["scope"]!="independent_validation" or report["status"]!="completed":raise ValueError("需要独立验证银行")
    samples=[]
    if len(list((output/"units").glob("task-*/completed.json")))!=len(plan["indices"]):raise ValueError("独立完成单元分母错误")
    for i,parent in zip(plan["indices"],plan["parent_ids"],strict=True):
        restored=verify_unit(output/"units"/f"task-{i}")
        if restored is None or restored[0]["task_id"]!=parent or parent in set(plan["blocked_ids"]):raise ValueError("独立父任务身份错误")
        if any(s["parent_id"]!=parent for s in restored[0]["samples"]):raise ValueError("独立查询父任务漂移")
        samples.extend(restored[0]["samples"])
    ids=[s["sample_id"] for s in samples]
    if len(ids)!=len(set(ids)) or ids!=report["sample_ids"]:raise ValueError("独立查询分母错误")
    for sample in samples:
        if sample["partition"]!="holdout":raise ValueError("独立验证父任务分组错误")
        validate_sample(sample,head_names=plan["head_names"],max_horizon=plan["protocol"]["model_config"]["max_horizon"],
            forbidden_ids=plan["forbidden_ids"],kind="student",hidden_dim=plan["protocol"]["model_config"]["hidden_dim"])
    return plan,samples


def audit(output):
    output=Path(output);plan,samples=read_independent(output)
    for p,digest in plan["hashes"].items():
        if ablation.short.sha256(Path(p))!=digest:raise ValueError(f"独立验证冻结来源变化：{p}")
    metadata,_,manifest=read_training_tasks();vehicle=VehicleConfig(**manifest["vehicle_model"])
    base=load_shared_planner(plan["coordinates"]);dynamics=DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    mapping=dict(zip(plan["parent_ids"],plan["indices"],strict=True))
    for s in samples:
        if (output/"STOP").exists():raise RuntimeError("独立审核收到STOP")
        task=reconstruct_dataset_task(metadata[mapping[s["parent_id"]]],root_seed=int(manifest["seed"]),vehicle=vehicle)
        args,margin=engine_arguments(task,vehicle);state=VehicleState.from_array(s["world_state"])
        expected_goal=local_goal(state,task.goal)
        np.testing.assert_allclose(s["goal"],[expected_goal.x,expected_goal.y,expected_goal.yaw],atol=1e-6,rtol=0)
        np.testing.assert_allclose(s["state"],[state.v,state.omega],atol=1e-6,rtol=0)
        meta=s["bev_metadata"];bev=BEVTensor(s["bev"],meta["resolution"],tuple(meta["extent"]),meta["channels"],meta["camera_projection"])
        *_,cache=student_candidates(base,bev,expected_goal,state,with_cache=True)
        for name,v in cache.items():np.testing.assert_array_equal(v,s[name])
        for h,evidence in enumerate(s["evidence"]):
            length=int(s["mask"][h].sum());path=Trajectory(NetworkSource._to_global(s["points"][h,:length],state),.2)
            if margin.check_trajectory(state,path)[0]!=bool(s["reference_safe"][h]) or args["terminal"].reached(VehicleState(*path.points[-1]),task.goal)!=bool(s["terminal_supported"][h]):raise ValueError("独立参考几何/末点不一致")
            states,commands=evidence["states"],evidence["commands"]
            np.testing.assert_array_equal(states[0],state.to_array())
            if len(states)!=len(commands)+1:raise ValueError("独立执行分母错误")
            hits=0;violations=int(not margin.pose_free(*states[0,:3]))
            for a,b,cmd in zip(states[:-1],states[1:],commands,strict=True):
                np.testing.assert_allclose(dynamics.step(VehicleState.from_array(a),ControlCmd(*cmd),.1).to_array(),b,rtol=0,atol=1e-10)
                hits+=not args["collision_checker"].swept_segment_free(a[:3],b[:3]);violations+=not margin.swept_segment_free(a[:3],b[:3])
            success=not hits and args["terminal"].reached(VehicleState.from_array(states[-1]),task.goal)
            if [int(success),int(bool(hits))]!=list(s["outcomes"][h]) or violations!=s["margin_steps"][h] or violations!=evidence["margin_steps"]:raise ValueError("独立执行标签不一致")
    result=dict(status="verified",parents=len(plan["parent_ids"]),queries=len(samples),
        plan_sha256=ablation.short.sha256(output/"plan.json"),report_sha256=ablation.short.sha256(output/"report.json"),
        unit_completion_sha256={f"task-{i}":ablation.short.sha256(output/"units"/f"task-{i}"/"completed.json") for i in plan["indices"]})
    atomic_write_json(output/"independent-review.json",result);print(result,flush=True);return result


def accept(output):
    output=Path(output);plan,samples=read_independent(output);review=ablation.paired.read(output/"independent-review.json")
    if plan["preflight"] or review["status"]!="verified":raise ValueError("入口预检不能晋级模型")
    if review["plan_sha256"]!=ablation.short.sha256(output/"plan.json") or review["report_sha256"]!=ablation.short.sha256(output/"report.json"):raise ValueError("验收报告身份变化")
    expected={f"task-{i}":ablation.short.sha256(output/"units"/f"task-{i}"/"completed.json") for i in plan["indices"]}
    if expected!=review["unit_completion_sha256"]:raise ValueError("独立单元审核后变化")
    for path,digest in plan["hashes"].items():
        if Path(path).suffix==".py" or path in (plan["policy"],plan["coordinates"]):
            if ablation.short.sha256(Path(path))!=digest:raise ValueError("独立验收模型或实现变化")
    new=load_scoring_planner(plan["policy"]);base=load_shared_planner(plan["coordinates"])
    indices=list(range(len(samples)));baseline=validation(base,samples,indices,"score",1);measured=validation(new,samples,indices,"score",1)
    gate=epoch_qualifies(measured,baseline,"score")
    result=dict(status="completed",independent_gate_passed=gate,baseline=baseline,selected=measured,
        scope="unseen student-phase parent queries; not formal closed-loop rate")
    atomic_write_json(output/"acceptance.json",result)
    if gate:
        provenance=torch.load(plan["policy"],weights_only=True,map_location="cpu")["provenance"]
        provenance.update(score_gate_passed=True,independent_score_gate_passed=True,
            independent_acceptance_sha256=ablation.short.sha256(output/"acceptance.json"))
        if not (output/"accepted.pt").exists():save_scoring_planner(output/"accepted.pt",new,provenance=provenance)
        else:
            saved=torch.load(output/"accepted.pt",weights_only=True,map_location="cpu")
            if saved["provenance"]!=provenance or any(not torch.equal(v,saved["model_state"][k]) for k,v in new.state_dict().items()):raise ValueError("已晋级模型漂移")
    print(result,flush=True);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("panel","collect","audit","accept","closed","audit-closed"))
    p.add_argument("--output",type=Path);p.add_argument("--source-bank",type=Path);p.add_argument("--coordinates",type=Path)
    p.add_argument("--checkpoint",type=Path);p.add_argument("--seconds",type=float,default=3600)
    p.add_argument("--resume",action="store_true");p.add_argument("--preflight",action="store_true");p.add_argument("--small",action="store_true")
    a=p.parse_args();torch.set_num_threads(1)
    if a.action=="panel":
        import json
        print(json.dumps(fresh_panel(a.source_bank),sort_keys=True));return
    if a.action=="collect":collect(a.output,a.source_bank,a.coordinates,a.checkpoint,seconds=a.seconds,resume=a.resume,preflight=a.preflight)
    elif a.action=="audit":audit(a.output)
    elif a.action=="accept":accept(a.output)
    elif a.action=="closed":
        indices=None
        if a.small:
            protocol,_=protocol_and_forbidden();metadata,_,_=evaluation.evaluation_tasks(protocol)
            groups={}
            for i,row in enumerate(metadata):groups.setdefault(row["scene_name"],[]).append(i)
            indices=sorted(i for _,values in sorted(groups.items()) for i in sorted(values,key=lambda x:hashlib.sha256(f"small-shared-v1|{x}".encode()).hexdigest())[:3])
        evaluation.run(a.output,a.checkpoint,indices=indices,seconds=a.seconds,resume=a.resume,preflight=a.preflight,
            model_loader=load_scoring_planner,model_code_paths=(Path(__file__),))
    else:evaluation.audit(a.output,seconds=a.seconds,resume=a.resume,model_loader=load_scoring_planner)


if __name__=="__main__":main()
