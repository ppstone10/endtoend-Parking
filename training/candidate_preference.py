"""Learn whether changing the old neural choice helps; retain it unless confident."""
from collections import Counter

import numpy as np
import torch
from torch import nn

from training import candidate_sequence_fit as fitting


HARM,TIE,GAIN = 0,1,2


class CandidatePreference(nn.Module):
    def __init__(self,center,scale):
        super().__init__()
        self.candidate = fitting.CandidateSequenceScore('bev_trajectory',center,scale)

    def forward(self,scalar,sequence,left,right):
        values = self.candidate(scalar,sequence)
        difference = values[right,0]-values[left,0]
        tie = (values[right,1]+values[left,1])*.5
        return torch.stack((-difference,tie,difference),dim=-1)

    @torch.no_grad()
    def choose(self,group):
        frame = group['frame']
        features = np.asarray(frame['features'],dtype=np.float32)
        original = frame['names'].index(frame['selected'])
        eligible = [i for i in range(len(features)) if i!=original and features[i,9]>=max(.08,.3*features[original,9])]
        if not eligible:return frame['selected']
        scalar = fitting.old.score_inputs(group['context'],frame['names'],features,True)
        logits = self(scalar,group['sequence'],torch.tensor([original]*len(eligible)),torch.tensor(eligible))
        probabilities = logits.softmax(-1).numpy()
        best = max(range(len(eligible)),key=lambda i:(probabilities[i,GAIN],-probabilities[i,HARM]))
        if probabilities[best,GAIN]>=.55 and probabilities[best,HARM]<=.15:
            return frame['names'][eligible[best]]
        return frame['selected']


def initialize(groups,old_head):
    initial = fitting.initialize('bev_trajectory',groups,old_head)
    model = CandidatePreference(initial.center,initial.scale)
    model.candidate.load_state_dict(initial.state_dict())
    with torch.no_grad():
        model.candidate.output.weight.zero_()
        model.candidate.output.bias.copy_(torch.tensor([0.,2.]))
    return model


def pair_indices(groups):
    query_counts = Counter(g['parent_id'] for g in groups)
    left,right,labels,weights = [],[],[],[]
    offset = 0
    for group in groups:
        names = group['frame']['names']
        original = names.index(group['frame']['selected'])
        outcomes = group['outcomes']
        assert [o['head'] for o in outcomes]==names
        features = np.asarray(group['frame']['features'])
        eligible = [i for i in range(len(names)) if i!=original and features[i,9]>=max(.08,.3*features[original,9])]
        for index in eligible:
            left.append(offset+original)
            right.append(offset+index)
            labels.append(TIE+int(outcomes[index]['success'])-int(outcomes[original]['success']))
            weights.append(1/(len(query_counts)*query_counts[group['parent_id']]*len(eligible)))
        offset+=len(names)
    return torch.tensor(left),torch.tensor(right),torch.tensor(labels),torch.tensor(weights,dtype=torch.float32)


def train(groups,old_head,budget):
    if any(g['partition']!='fit' for g in groups):raise ValueError('fit parents only')
    torch.manual_seed(20261125)
    model = initialize(groups,old_head)
    scalar = torch.cat([fitting.old.score_inputs(g['context'],g['frame']['names'],g['frame']['features'],True) for g in groups])
    sequence = torch.cat([g['sequence'] for g in groups])
    left,right,labels,weights = pair_indices(groups)
    frequencies = torch.stack([weights[labels==label].sum() for label in range(3)])
    if not bool((frequencies>0).all()):raise ValueError('need harm/tie/gain training parents')
    class_weights = frequencies.sum()/(3*frequencies)
    anchors = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(),lr=.003)
    history = []
    for update in range(1,201):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        losses = nn.functional.cross_entropy(model(scalar,sequence,left,right),labels,weight=class_weights,reduction='none')
        loss = (losses*weights).sum()+.01*sum((p-a).square().mean() for p,a in zip(model.parameters(),anchors,strict=True))
        if not bool(torch.isfinite(loss)):raise ValueError('nonfinite candidate preference loss')
        loss.backward()
        optimizer.step()
        if update%20==0:history.append(dict(update=update,loss=float(loss.detach())))
    return model.eval(),dict(history=history,pairs=len(labels),class_counts=torch.bincount(labels,minlength=3).tolist(),
        fit_parent_ids=sorted({g['parent_id'] for g in groups}))


def metrics(model,groups):
    chosen = [model.choose(g) for g in groups]
    selected = [dict(g,frame=dict(g['frame'],selected=name)) for g,name in zip(groups,chosen,strict=True)]
    result = fitting.old.selection_metrics(None,selected)
    recovered,introduced = set(),set()
    result.update(recovered=0,introduced=0,switches=0)
    for group,name in zip(groups,chosen,strict=True):
        outcomes = {o['head']:o for o in group['outcomes']}
        original,new = outcomes[group['frame']['selected']],outcomes[name]
        gain,harm = not original['success'] and new['success'],not original['collision'] and new['collision']
        result['recovered']+=int(gain)
        result['introduced']+=int(harm)
        result['switches']+=int(name!=group['frame']['selected'])
        if gain:recovered.add(group['parent_id'])
        if harm:introduced.add(group['parent_id'])
    original_metrics = fitting.old.selection_metrics(None,groups)
    for scene,row in result['scenes'].items():
        row['old_arrived']=original_metrics['scenes'][scene]['arrived']
        row['old_collision']=original_metrics['scenes'][scene]['collision']
    result.update(recovered_parent_ids=sorted(recovered),introduced_parent_ids=sorted(introduced))
    return result
