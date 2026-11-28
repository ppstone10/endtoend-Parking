"""重放拟合父任务，认证冻结NN已有目标前缀的实际MPC执行。"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments import shared_planner_ablation as ablation
from experiments.closed_loop_evaluation import reconstruct_dataset_task
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from experiments.portfolio_mpc_handoff import NominalPreviewMPC
from experiments.shared_planner_bank import engine_arguments, read_training_tasks
from experiments.shared_planner_execution import StudentSource, held_execution, student_candidates, local_goal
from experiments.shared_planner_labels import goal_prefix_label
from interfaces import Trajectory, VehicleState, ControlCmd
from model.shared_planner import load_shared_planner
from runtime import ClosedLoopEngine, NetworkSource
from sim import VehicleConfig, DifferentialDriveModel
from training.reporting import atomic_write_json
from training.shared_planner_fit import checked_bank


def collect(output, bank, checkpoint, *, parents=None, seconds=1800, resume=False):
    plan, samples = checked_bank(bank, "score", checkpoint)
    metadata, starts, manifest = read_training_tasks()
    vehicle = VehicleConfig(**manifest["vehicle_model"])
    grouped = defaultdict(list)
    for row in samples:
        if row["partition"] == "fit" and not row["outcomes"][:, 0].any():
            grouped[row["parent_id"]].append(row)
    mapping = dict(zip(plan["parent_ids"], plan["indices"], strict=True))
    chosen = sorted(grouped, key=lambda p:mapping[p])
    if parents is not None:
        chosen = chosen[:parents]
    output=Path(output); output.mkdir(parents=True, exist_ok=resume)
    hashes=dict(plan["hashes"])
    files=[Path(__file__), Path("training/shared_planner_fit.py"), Path(bank)/"plan.json",
           Path(bank)/"report.json", Path(bank)/"independent-review.json", Path(checkpoint)]
    hashes.update({str(p.resolve()):ablation.short.sha256(p) for p in files})
    run_plan=dict(schema="shared-stop-repair-bank-v1", bank=str(Path(bank).resolve()),
        checkpoint=str(Path(checkpoint).resolve()), parent_ids=chosen, hashes=hashes, seconds=seconds,
        supervision="NN full decoded points, certified prefix actual MPC; fit parents only")
    with exploration_lock(output):
        if (output/"plan.json").exists():
            if ablation.paired.read(output/"plan.json")!=run_plan:raise ValueError("停止修复恢复身份变化")
        else:atomic_write_json(output/"plan.json",run_plan)
        budget=ablation.RunBudget(output,seconds,ablation.paired.read(output/"execution.json")["active_elapsed_seconds"] if resume else 0.)
        identity={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns) for n in hashes}
        def verify():
            if any((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)!=v for n,v in identity.items()):raise ValueError("停止修复冻结输入变化")
        store=ExplorationStore(output,verify,budget); model=load_shared_planner(checkpoint)
        if resume and (output/"report.json").exists() and ablation.paired.read(output/"report.json")["status"]=="completed":
            existing=[]
            for parent in chosen:
                restored=verify_unit(output/"units"/f"task-{mapping[parent]}")
                if restored is None or restored[0]["parent_id"]!=parent:raise ValueError("停止修复完成单元漂移")
                existing.extend(restored[0]["receipts"])
            report=ablation.paired.read(output/"report.json")
            if report["parents"]!=len(chosen) or report["tested"]!=len(existing) or report["eligible"]!=sum(r["eligible"] for r in existing):raise ValueError("停止修复完成分母漂移")
            verify();print("SKIP VERIFIED completed stop-repair bank",flush=True);return report

        def one_parent(parent):
            index=mapping[parent]
            task=reconstruct_dataset_task(metadata[index],root_seed=int(manifest["seed"]),vehicle=vehicle)
            _,pipeline=ablation.sensor_components(task.task,vehicle,model_config=model.model_config)
            controller=NominalPreviewMPC(dt=.1,horizon=10,seed=index,**vehicle.mpc_kwargs())
            source=StudentSource(pipeline,model,budget,controller,vehicle,record=True)
            args,margin=engine_arguments(task,vehicle)
            ClosedLoopEngine(mpc=controller,source=source,max_steps=600,**args).run(VehicleState.from_array(starts[index]),task.goal)
            receipts=[]
            for sample in grouped[parent]:
                contexts=[c for c in source.contexts if c.step==sample["step"] and np.array_equal(c.state.to_array(),sample["world_state"])]
                if len(contexts)!=1:raise ValueError("无法精确还原原学生查询/MPC快照")
                context=contexts[0]
                np.testing.assert_array_equal(context.bev.data,sample["bev"])
                *_,cache=student_candidates(model,context.bev,local_goal(context.state,task.goal),context.state,with_cache=True)
                for key,value in cache.items():np.testing.assert_array_equal(value,sample[key])
                for h,name in enumerate(plan["head_names"]):
                    budget.check()
                    raw=Trajectory(sample["student_points"][h],.2)
                    prefix=goal_prefix_label(raw,context.state,task.goal,margin,args["terminal"])
                    if prefix is None or prefix.horizon==int(sample["mask"][h].sum()):continue
                    world=Trajectory(NetworkSource._to_global(prefix.points,context.state),.2)
                    evidence=held_execution(context,world,goal=task.goal,vehicle=vehicle,engine_kwargs=args,
                        margin_checker=margin,budget=budget,max_steps=600-context.step)
                    eligible=evidence["success"] and not evidence["collision"] and evidence["margin_steps"]==0
                    receipts.append(dict(sample_id=sample["sample_id"],parent_id=parent,head=h,head_name=name,
                        native_length=int(sample["mask"][h].sum()),target_length=prefix.horizon,
                        eligible=bool(eligible),evidence=evidence))
            return dict(parent_id=parent,index=index,receipts=receipts)

        rows=[]
        try:
            for parent in chosen:
                payload,_=store.execute(f"task-{mapping[parent]}",lambda _,p=parent:one_parent(p))
                rows.append(payload)
                atomic_write_json(output/"progress.json",dict(completed=len(rows),count=len(chosen)))
        except BaseException as exc:
            atomic_write_json(output/"report.json",dict(status="interrupted",error=str(exc),completed=len(rows)));budget.save();raise
        receipts=[r for row in rows for r in row["receipts"]]
        result=dict(status="completed",parents=len(rows),tested=len(receipts),eligible=sum(r["eligible"] for r in receipts),
            eligible_parents=len({r["parent_id"] for r in receipts if r["eligible"]}),elapsed_seconds=budget.elapsed())
        atomic_write_json(output/"report.json",result);budget.save();print(result,flush=True)


def audited_receipts(output):
    output=Path(output);plan=ablation.paired.read(output/"plan.json")
    if ablation.paired.read(output/"report.json")["status"]!="completed":raise ValueError("修复银行未完整完成")
    for n,digest in plan["hashes"].items():
        if ablation.short.sha256(Path(n))!=digest:raise ValueError(f"修复来源变化：{n}")
    _,samples=checked_bank(plan["bank"],"score",plan["checkpoint"])
    source={s["sample_id"]:s for s in samples};metadata,_,manifest=read_training_tasks()
    vehicle=VehicleConfig(**manifest["vehicle_model"]);dynamics=DifferentialDriveModel(**vehicle.vehicle_model_kwargs())
    receipts=[];completions={}
    for unit in sorted((output/"units").glob("task-*")):
        verified=verify_unit(unit)
        if verified is None:raise ValueError("修复单元未完成")
        row=verified[0];completions[unit.name]=ablation.short.sha256(unit/"completed.json")
        task=reconstruct_dataset_task(metadata[row["index"]],root_seed=int(manifest["seed"]),vehicle=vehicle)
        args,margin=engine_arguments(task,vehicle)
        for receipt in row["receipts"]:
            sample=source[receipt["sample_id"]]
            if sample["partition"]!="fit" or sample["parent_id"]!=receipt["parent_id"]:raise ValueError("留出数据禁止停止拟合")
            start=VehicleState.from_array(sample["world_state"]);head=receipt["head"]
            prefix=goal_prefix_label(Trajectory(sample["student_points"][head],.2),start,task.goal,margin,args["terminal"])
            if prefix is None or prefix.horizon!=receipt["target_length"]:raise ValueError("NN停止前缀不一致")
            evidence=receipt["evidence"];states=evidence["states"];commands=evidence["commands"]
            np.testing.assert_array_equal(states[0],start.to_array())
            if len(states)!=len(commands)+1:raise ValueError("修复动力学分母错误")
            hits=0;violations=int(not margin.pose_free(*states[0,:3]))
            for a,b,cmd in zip(states[:-1],states[1:],commands,strict=True):
                np.testing.assert_allclose(dynamics.step(VehicleState.from_array(a),ControlCmd(*cmd),.1).to_array(),b,rtol=0,atol=1e-10)
                hits+=not args["collision_checker"].swept_segment_free(a[:3],b[:3]);violations+=not margin.swept_segment_free(a[:3],b[:3])
            arrival=not hits and args["terminal"].reached(VehicleState.from_array(states[-1]),task.goal)
            if bool(arrival)!=evidence["success"] or bool(hits)!=evidence["collision"] or violations!=evidence["margin_steps"]:raise ValueError("修复实际执行标签不一致")
            if receipt["eligible"]!=bool(arrival and not hits and violations==0):raise ValueError("不合格停止前缀作正例")
            receipts.append(receipt)
    if len(completions)!=len(plan["parent_ids"]):raise ValueError("修复父任务分母错误")
    result=dict(status="verified",parents=len(completions),receipts=len(receipts),eligible=sum(r["eligible"] for r in receipts),
        plan_sha256=ablation.short.sha256(output/"plan.json"),report_sha256=ablation.short.sha256(output/"report.json"),unit_completion_sha256=completions)
    atomic_write_json(output/"independent-review.json",result);print(result,flush=True)
    return plan,samples,receipts


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("collect","audit"))
    p.add_argument("--output",type=Path,required=True);p.add_argument("--bank",type=Path);p.add_argument("--checkpoint",type=Path)
    p.add_argument("--parents",type=int);p.add_argument("--seconds",type=float,default=1800);p.add_argument("--resume",action="store_true")
    a=p.parse_args();torch.set_num_threads(1)
    if a.action=="audit":audited_receipts(a.output)
    else:
        if a.bank is None or a.checkpoint is None:p.error("collect需要bank/checkpoint")
        if a.parents is not None and a.parents<1:p.error("parents须正数")
        collect(a.output,a.bank,a.checkpoint,parents=a.parents,seconds=a.seconds,resume=a.resume)


if __name__=="__main__":main()
