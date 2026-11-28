"""只拟合NN停止线性头：坐标逐值保持，正标签须经实际MPC认证。"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments import shared_planner_ablation as ablation
from experiments.shared_stop_repair_bank import audited_receipts
from interfaces import VehicleState
from model.shared_planner import load_shared_planner, save_shared_planner
from model.shared_planner_scoring import native_prefix_mask
from training.reporting import atomic_write_json
from training.shared_stop_features import frozen_hidden,stop_logits_from_hidden,coordinate_fingerprint


def native_support(model,features,samples,indices):
    supported=[];groups={}
    with torch.no_grad():
        for i in indices:
            logits=stop_logits_from_hidden(model,features[i][None],native=True)
            length=native_prefix_mask(logits,model.stop_threshold).sum(-1).long()[0]
            points=torch.as_tensor(samples[i]["student_points"])[torch.arange(len(length)),length-1]
            delta=points-torch.as_tensor(samples[i]["goal"])
            ok=(delta[:,:2].norm(dim=-1)<samples[i]["tol_pos"]) & (
                torch.atan2(delta[:,2].sin(),delta[:,2].cos()).abs()<samples[i]["tol_yaw"])
            supported.extend(ok.tolist())
            scene=samples[i]["scene_name"];groups[scene]=groups.get(scene,0)+int(ok.sum())
    return dict(supported=sum(supported),heads=len(supported),by_scene=groups,mask=supported)


def stop_objective(logits,old,targets,anchors):
    repaired=targets>0
    if repaired.any():
        horizon=logits.shape[-1]
        truth=torch.arange(horizon)[None,None]>=targets[...,None]-1
        positive=truth.sum(-1).clamp_min(1);negative=(~truth).sum(-1).clamp_min(1)
        weights=torch.where(truth,.5/positive[...,None],.5/negative[...,None])
        imitation=(F.binary_cross_entropy_with_logits(logits,truth.float(),reduction="none")*weights).sum(-1)[repaired].mean()
    else:imitation=logits.sum()*0.
    retention=(logits-old).square().mean(-1)[anchors].mean() if anchors.any() else logits.sum()*0.
    return imitation+.1*retention


def fit(output, repair_bank, *, epochs=8, smoke=False,seconds=1800):
    if not smoke:
        output=Path(output);output.mkdir(parents=True,exist_ok=False)
    plan,samples,receipts=audited_receipts(repair_bank)
    positive=[r for r in receipts if r["eligible"]]
    if not positive or not smoke and len({r["parent_id"] for r in positive})<8:
        raise ValueError("正式停止修复至少8个实际MPC合格拟合父任务；smoke仅检查不导出")
    torch.manual_seed(20261123)
    model=load_shared_planner(plan["checkpoint"])
    original=torch.load(plan["checkpoint"],map_location="cpu",weights_only=True)["provenance"]
    coordinate_id=coordinate_fingerprint(model)
    for name,p in model.named_parameters():p.requires_grad_(".stop_head." in name)
    parameters=[p for p in model.parameters() if p.requires_grad]
    start_parameters=[p.detach().clone() for p in parameters]
    hashes=dict(plan["hashes"])
    hashes.update({str(Path(p).resolve()):ablation.short.sha256(Path(p)) for p in (
        __file__,"training/shared_stop_features.py",Path(repair_bank)/"plan.json",Path(repair_bank)/"report.json",
        Path(repair_bank)/"independent-review.json",plan["checkpoint"])})
    run_plan=dict(schema="shared-stop-fit-v1",repair_bank=str(Path(repair_bank).resolve()),hashes=hashes,
        epochs=epochs,learning_rate=.0001,anchor_weight=.1,batch_size=4,seed=20261123,
        coordinate_fingerprint=coordinate_id,scope="development_only",seconds=seconds,torch_version=str(torch.__version__))
    budget=None if smoke else ablation.RunBudget(output,seconds)
    identity={n:(Path(n).stat().st_size,Path(n).stat().st_mtime_ns) for n in hashes}
    def verify():
        if budget is not None:budget.check()
        if any((Path(n).stat().st_size,Path(n).stat().st_mtime_ns)!=v for n,v in identity.items()):raise ValueError("停止拟合输入身份变化")
    if not smoke:atomic_write_json(output/"plan.json",run_plan)
    by_id={s["sample_id"]:i for i,s in enumerate(samples)}
    targets=torch.full((len(samples),len(model.head_names)),-1,dtype=torch.long)
    for r in positive:targets[by_id[r["sample_id"]],r["head"]]=r["target_length"]
    fit_indices=[i for i,s in enumerate(samples) if s["partition"]=="fit" and (s["eligible"].any() or (targets[i]>0).any())]
    held=[i for i,s in enumerate(samples) if s["partition"]=="holdout"]
    needed=sorted(set(fit_indices+held));features={}
    for i in needed:
        verify();features[i]=frozen_hidden(model,samples[i])
    initial=native_support(model,features,samples,held)
    optimizer=torch.optim.Adam(parameters,lr=1e-4)
    history=[];states=[]
    rounds=1 if smoke else epochs
    for epoch in range(rounds):
        order=np.random.default_rng(20261123+epoch).permutation(fit_indices).tolist();total=0.;steps=0
        if smoke:order=sorted(order,key=lambda i:not bool((targets[i]>0).any()))
        for start in range(0,len(order),4):
            verify()
            chosen=order[start:start+4]
            logits=stop_logits_from_hidden(model,torch.stack([features[i] for i in chosen]))
            old=torch.as_tensor(np.stack([samples[i]["student_stop_logits"] for i in chosen]))
            anchors=torch.as_tensor(np.stack([samples[i]["eligible"] for i in chosen]),dtype=torch.bool)
            loss=stop_objective(logits,old,targets[chosen],anchors)
            if not torch.isfinite(loss):raise ValueError("停止修复损失非有限")
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True);optimizer.step()
            total+=float(loss.detach());steps+=1
            if smoke:break
        validation=native_support(model,features,samples,held)
        protected_lost=sum(a and not b for a,b in zip(initial["mask"],validation["mask"],strict=True))
        gate=validation["supported"]>initial["supported"] and protected_lost==0
        for scene,count in initial["by_scene"].items():
            if scene.startswith(("S4_","S8_")) and validation["by_scene"].get(scene,0)<count:gate=False
        row=dict(epoch=epoch+1,loss=total/steps,validation=validation,protected_lost=protected_lost,gate=gate)
        history.append(row);states.append(deepcopy(model.state_dict()))
        print("stop",epoch+1,validation["supported"],protected_lost,gate,flush=True)
    if coordinate_fingerprint(model)!=coordinate_id:raise ValueError("停止修复改变了坐标/编码参数")
    if smoke:
        if not any(not torch.equal(p,before) for p,before in zip(parameters,start_parameters,strict=True)):
            raise ValueError("停止修复冒烟未更新停止参数")
        result=dict(status="passed_one_batch_only",formal=False,checkpoint_exported=False,
            loss=history[0]["loss"],coordinate_parameters_unchanged=True,stop_parameters_changed=True)
        print(result,flush=True);return result
    qualified=[i for i,r in enumerate(history) if r["gate"]]
    best=max(qualified,key=lambda i:history[i]["validation"]["supported"]) if qualified else min(range(epochs),key=lambda i:history[i]["loss"])
    model.load_state_dict(states[best])
    verify()
    provenance=dict(original,coordinates_trained=True,coordinate_gate_passed=bool(qualified),
        score_trained=False,score_gate_passed=False,closed_loop_qualified=False,
        stop_repair_trained=True,stop_repair_development_gate=bool(qualified),
        coordinate_fingerprint=coordinate_id,stop_fit_plan_sha256=ablation.short.sha256(output/"plan.json"))
    save_shared_planner(output/"candidate.pt",model,provenance=provenance)
    result=dict(status="completed",history=history,initial=initial,best_epoch=best+1,
        development_gate_passed=bool(qualified),coordinates_unchanged=True,
        candidate_sha256=ablation.short.sha256(output/"candidate.pt"),independent_acceptance_required=True)
    atomic_write_json(output/"report.json",result);budget.save();return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--repair-bank",type=Path,required=True)
    p.add_argument("--output",type=Path);p.add_argument("--epochs",type=int,default=8);p.add_argument("--smoke",action="store_true")
    p.add_argument("--seconds",type=float,default=1800)
    a=p.parse_args();torch.set_num_threads(1)
    if not 1<=a.epochs<=16 or not a.smoke and a.output is None:p.error("需要输出目录和1..16轮固定预算")
    fit(a.output,a.repair_bank,epochs=a.epochs,smoke=a.smoke,seconds=a.seconds)


if __name__=="__main__":main()
