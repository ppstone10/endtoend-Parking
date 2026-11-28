"""从已审核单次上下文重放冻结GRU特征，供停止头离线拟合。"""

import hashlib
import json

import torch

from training.shared_planner_data import SCORE_PREFIXES


def coordinate_fingerprint(model):
    digest=hashlib.sha256(json.dumps(model.model_config,sort_keys=True).encode())
    for name,value in sorted(model.state_dict().items()):
        if name.startswith(SCORE_PREFIXES) or ".stop_head." in name:continue
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def stop_logits_from_hidden(model,hidden,*,native=False):
    # B,K,N,H -> K,B*N,H，保持与真实解码相同的各头线性层。
    batch,heads,horizon,width=hidden.shape
    weights=torch.stack([h.stop_head.weight for h in model.trajectory_heads]).transpose(1,2)
    biases=torch.stack([h.stop_head.bias for h in model.trajectory_heads])
    if native:
        return torch.stack([(torch.bmm(hidden[:,:,t].transpose(0,1),weights)+biases[:,None]).squeeze(-1)
            for t in range(horizon)],dim=2).permute(1,0,2)
    values=hidden.permute(1,0,2,3).reshape(heads,batch*horizon,width)
    return (torch.bmm(values,weights)+biases[:,None]).reshape(heads,batch,horizon).permute(1,0,2)


@torch.no_grad()
def frozen_hidden(model,sample):
    context=torch.as_tensor(sample["student_context"],dtype=torch.float32)[None]
    heads=model.trajectory_heads;count=len(heads)
    def parameters(attribute):
        layers=[getattr(h,attribute) for h in heads]
        return torch.stack([m.weight for m in layers]).transpose(1,2),torch.stack([m.bias for m in layers])
    def linear(value,weight):return torch.bmm(value,weight[0])+weight[1][:,None]
    shared=context[None].expand(count,-1,-1)
    hidden=linear(shared,parameters("context_projection")).tanh()
    previous=context.new_zeros(count,1,3)
    cells=[h.gru_cell for h in heads]
    input_gate=(torch.stack([c.weight_ih for c in cells]).transpose(1,2),torch.stack([c.bias_ih for c in cells]))
    hidden_gate=(torch.stack([c.weight_hh for c in cells]).transpose(1,2),torch.stack([c.bias_hh for c in cells]))
    input_weights,point_weights=parameters("input_projection"),parameters("point_head")
    features=[];points=[]
    for _ in range(model.max_horizon):
        value=linear(torch.cat((shared,previous),dim=-1),input_weights).tanh()
        ir,iz,inn=linear(value,input_gate).chunk(3,dim=-1)
        hr,hz,hn=linear(hidden,hidden_gate).chunk(3,dim=-1)
        reset,update=(ir+hr).sigmoid(),(iz+hz).sigmoid()
        candidate=(inn+reset*hn).tanh();hidden=candidate+update*(hidden-candidate)
        previous=linear(hidden,point_weights)
        features.append(hidden);points.append(previous)
    result=torch.stack(features,dim=2).permute(1,0,2,3)
    predicted=torch.stack(points,dim=2).permute(1,0,2,3)
    torch.testing.assert_close(predicted[0],torch.as_tensor(sample["student_points"]),atol=0,rtol=0)
    # 展平B*N可能改变BLAS舍入；以原始每步B1算式验证停止权重。
    stop_weights=parameters("stop_head")
    logits=torch.stack([linear(x,stop_weights).squeeze(-1) for x in features],dim=2).permute(1,0,2)
    torch.testing.assert_close(logits[0],torch.as_tensor(sample["student_stop_logits"]),atol=0,rtol=0)
    return result[0]
