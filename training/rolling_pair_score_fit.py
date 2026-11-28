"""One fit-domain loss contrast: full-future BCE plus within-query risk ranking."""
from collections import Counter

import torch
from torch import nn

from training import rolling_score_fit as fitting


def ranking_pairs(groups):
    queries = Counter(g['parent_id'] for g in groups)
    good_indices,bad_indices,weights = [],[],[]
    offset = 0
    for group in groups:
        good = [i for i,o in enumerate(group['outcomes']) if o['success'] and not o['collision']]
        bad = [i for i,o in enumerate(group['outcomes']) if o['collision']]
        pairs = [(g,b) for g in good for b in bad]
        for g,b in pairs:
            good_indices.append(offset+g)
            bad_indices.append(offset+b)
            weights.append(1/(len(queries)*queries[group['parent_id']]*len(pairs)))
        offset += len(group['outcomes'])
    return torch.tensor(good_indices,dtype=torch.long),torch.tensor(bad_indices,dtype=torch.long),torch.tensor(weights,dtype=torch.float32)


def train_pair_score(groups,old_head,budget):
    if any(g['partition']!='fit' for g in groups):
        raise ValueError('pair training only accepts fit parents')
    torch.manual_seed(20261124)
    score = fitting.initialize_score('context_full',groups,old_head)
    x = torch.cat([fitting.score_inputs(g['context'],g['frame']['names'],g['frame']['features'],True) for g in groups])
    labels = torch.tensor([o['collision'] for g in groups for o in g['outcomes']],dtype=torch.float32)
    weights = fitting.candidate_weights(groups)
    prevalence = (labels*weights).sum()
    assert 0 < prevalence < 1
    good,bad,pair_weights = ranking_pairs(groups)
    assert len(good)>0
    anchors = [p.detach().clone() for p in score.parameters()]
    optimizer = torch.optim.Adam(score.parameters(),lr=.005)
    history = []
    for update in range(1,201):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        logits = score(x)[:,1]
        bce = (nn.functional.binary_cross_entropy_with_logits(logits,labels,
            pos_weight=(1-prevalence)/prevalence,reduction='none')*weights).sum()
        ranking = (nn.functional.softplus(.25+logits[good]-logits[bad])*pair_weights).sum()
        anchor = .01*sum((p-a).square().mean() for p,a in zip(score.parameters(),anchors,strict=True))
        loss = bce+.5*ranking+anchor
        if not bool(torch.isfinite(loss)):raise ValueError('nonfinite pair score loss')
        loss.backward()
        optimizer.step()
        if update%20==0:history.append(dict(update=update,loss=float(loss.detach()),bce=float(bce.detach()),ranking=float(ranking.detach())))
    return score.eval(),dict(history=history,pairs=len(good),margin=.25,ranking_coefficient=.5,
        fit_parent_ids=sorted({g['parent_id'] for g in groups}))
