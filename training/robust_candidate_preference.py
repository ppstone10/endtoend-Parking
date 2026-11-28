"""The existing preference network, trained with empirical paired-future targets."""
from __future__ import annotations

import torch
from torch import nn

from training import candidate_preference as original
from training import candidate_sequence_fit as inputs


def first_middle(groups):
    parents={g['parent_id']for g in groups}
    result=[]
    for parent in sorted(parents):
        queries=sorted((g for g in groups if g['parent_id']==parent),key=lambda g:g['frame']['step'])
        if len(queries)!=4:raise ValueError('expected four frozen original queries per parent')
        result.extend(queries[:2])
    return result


def validate_targets(targets):
    if targets.ndim!=2 or targets.shape[1]!=3 or not targets.is_floating_point():
        raise ValueError('expected floating three-class targets')
    if not bool(torch.isfinite(targets).all() and (targets>=0).all() and (targets<=1).all()):
        raise ValueError('invalid target probability')
    if not torch.allclose(targets.sum(1),torch.ones(len(targets),dtype=targets.dtype),atol=1e-6,rtol=0):
        raise ValueError('target rows must sum to one')


def pair_data(groups,arm):
    if arm not in ('hard','soft'):raise ValueError('unknown target arm')
    left,right,hard,weights=original.pair_indices(groups)
    targets=nn.functional.one_hot(hard,num_classes=3).to(torch.float32)
    if arm=='soft':
        rows=[]
        for group in groups:
            frame=group['frame']
            names=frame['names']
            current=names.index(frame['selected'])
            features=frame['features']
            futures=group['future_outcomes']
            if len(futures)!=3:raise ValueError('three paired futures required')
            if any(set(future)!=set(names)for future in futures):raise ValueError('future candidate set mismatch')
            for index,name in enumerate(names):
                if index==current or features[index][9]<max(.08,.3*features[current][9]):continue
                labels=[1+int(future[name]['success'])-int(future[frame['selected']]['success'])for future in futures]
                rows.append(torch.bincount(torch.tensor(labels),minlength=3).to(torch.float32)/3)
        targets=torch.stack(rows)
        if len(targets)!=len(hard):raise ValueError('pair ordering mismatch')
    validate_targets(targets)
    frequencies=(targets*weights[:,None]).sum(0)
    if not bool((frequencies>0).all()):raise ValueError('all three training classes required')
    class_weights=frequencies.sum()/(3*frequencies)
    return left,right,targets,weights,class_weights


def weighted_loss(logits,targets,weights,class_weights):
    validate_targets(targets)
    # Explicit unreduced form avoids different hard/soft weighted-mean denominators.
    return (nn.functional.cross_entropy(logits,targets,weight=class_weights,reduction='none')*weights).sum()


def train(groups,old_head,budget,arm,*,updates=200):
    if any(g['partition']!='fit'for g in groups):raise ValueError('fit only')
    torch.manual_seed(20261125)
    model=original.initialize(groups,old_head)
    scalar=torch.cat([inputs.old.score_inputs(g['context'],g['frame']['names'],g['frame']['features'],True)for g in groups])
    sequence=torch.cat([g['sequence']for g in groups])
    left,right,targets,weights,class_weights=pair_data(groups,arm)
    anchors=[p.detach().clone()for p in model.parameters()]
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    history=[]
    for update in range(1,updates+1):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        loss=weighted_loss(model(scalar,sequence,left,right),targets,weights,class_weights)+.01*sum(
            (p-a).square().mean()for p,a in zip(model.parameters(),anchors,strict=True))
        if not bool(torch.isfinite(loss)):raise ValueError('nonfinite training loss')
        loss.backward()
        optimizer.step()
        if update%20==0 or update==updates:history.append(dict(update=update,loss=float(loss.detach())))
    report=dict(arm=arm,updates=updates,pairs=len(targets),class_weights=class_weights.tolist(),
        class_mass=targets.sum(0).tolist(),fit_parent_ids=sorted({g['parent_id']for g in groups}),history=history)
    return model.eval(),report
