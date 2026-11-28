"""Fixed candidate/BEV representation ablations; trajectory network is never optimized."""
import time

import torch
from torch import nn

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from training import rolling_score_fit as old
from training.candidate_sequence_inputs import candidate_sequence


ARMS = ('context_wide','trajectory','bev_trajectory','bev_joint')


class CandidateSequenceScore(nn.Module):
    def __init__(self,arm,center,scale):
        super().__init__()
        if arm not in ARMS:raise ValueError(arm)
        self.arm = arm
        self.register_buffer('center',center.clone())
        self.register_buffer('scale',scale.clone())
        width = 64 if arm=='context_wide' else 24
        self.scalar = nn.Sequential(nn.Linear(146,width),nn.Tanh())
        self.temporal = None if arm=='context_wide' else nn.Sequential(
            nn.Conv1d(8 if arm=='trajectory' else 62,24,3,padding=1),nn.Tanh(),
            nn.Conv1d(24,24,3,padding=1),nn.Tanh())
        self.output = nn.Linear(width+(48 if self.temporal is not None else 0),2)

    def forward(self,scalar,sequence):
        hidden = self.scalar((scalar-self.center)/self.scale)
        if self.temporal is not None:
            encoded = self.temporal(sequence[:,:8] if self.arm=='trajectory' else sequence)
            hidden = torch.cat((hidden,encoded.mean(2),encoded.amax(2)),dim=1)
        return self.output(hidden)

    @torch.no_grad()
    def risks(self,context,names,features,sequence):
        values = self(old.score_inputs(context,names,features,True),sequence).sigmoid()
        return (values.max(1).values if self.arm=='bev_joint' else values[:,1]).numpy()


def initialize(arm,groups,old_head):
    original,_,_ = old_head
    normalizer = old.initialize_score('context_full',groups,old_head)
    model = CandidateSequenceScore(arm,normalizer.center,normalizer.scale)
    with torch.no_grad():
        model.scalar[0].weight[:24].zero_()
        model.scalar[0].weight[:24,:13].copy_(original[0].weight)
        model.scalar[0].bias[:24].copy_(original[0].bias)
        model.output.weight.zero_()
        model.output.weight[:,:24].copy_(original[2].weight.expand(2,-1))
        model.output.bias.copy_(original[2].bias.expand(2))
    return model


def load_fit_groups(source,budget):
    bank = base.read(source/'B/bank.json')
    audit = base.read(source/'B/independent-review.json')
    acceptance = base.read(source/'acceptance-review.json')
    assert bank['schema']=='shared-selection-rolling-bank-v2' and acceptance['status']=='verified'
    assert base.digest(source/'B/bank.json')==audit['bank_sha256']==acceptance['bank_sha256']
    plan = base.read(source/'plan.json')
    length,width = plan['vehicle']['length'],plan['vehicle']['width']
    evidence = {r['key']:r for r in audit['units']}
    groups = []
    for group in bank['groups']:
        if group['partition']!='fit':continue
        budget.check()
        directory = source/'B/units'/group['input_cache_unit']
        assert evidence[group['input_cache_unit']]['completed_sha256']==base.digest(directory/'completed.json')
        row,_ = storage.verify_unit(directory)
        assert row['frames'][0]==group['frame']
        old.cache.verify_cache(row)
        captured = row['input_cache'][group['frame']['step']]
        assert captured['camera_projection']=='per_view_v2'
        sequence = torch.stack([candidate_sequence(group['frame']['candidates'][name]['points'],
            group['frame']['candidates'][name]['dt'],captured['state'],captured['global_goal'],
            captured['bev'],captured['extent'],length,width) for name in group['frame']['names']])
        groups.append(dict(group,context=captured['student_context'],sequence=sequence,
            sequence_sha256=base.trajectory_digest(sequence.numpy()),input_manifest_sha256=base.digest(directory/'completed.json')))
    assert len(groups)==128 and len({g['parent_id'] for g in groups})==32
    return groups


def metrics(model,groups):
    class BoundScore:
        def __init__(self,group):self.group=group
        def risks(self,context,names,features):
            indices = [self.group['frame']['names'].index(n) for n in names]
            return model.risks(context,names,features,self.group['sequence'][indices])
    # Reuse exactly the old movement/previous-reference selector and old metrics semantics.
    selected = []
    for group in groups:
        frame = group['frame']
        name = old.choose_candidate(BoundScore(group),frame,group['context'])
        selected.append(dict(group,frame=dict(frame,selected=name)))
    totals = old.selection_metrics(None,selected)
    # Compare new choices to their original baseline; metrics(None) deliberately has no changes.
    recovered,introduced,scenes = set(),set(),{}
    totals.update(recovered=0,introduced=0,switches=0)
    for group,new_group in zip(groups,selected,strict=True):
        by_name = {o['head']:o for o in group['outcomes']}
        original,new = by_name[group['frame']['selected']],by_name[new_group['frame']['selected']]
        gain = not original['success'] and new['success']
        harm = not original['collision'] and new['collision']
        totals['recovered']+=int(gain)
        totals['introduced']+=int(harm)
        totals['switches']+=int(group['frame']['selected']!=new_group['frame']['selected'])
        if gain:recovered.add(group['parent_id'])
        if harm:introduced.add(group['parent_id'])
        scene = group['parent_id'].split('-')[0]
        row = scenes.setdefault(scene,dict(arrived=0,collision=0,old_arrived=0,old_collision=0))
        for key,value in [('arrived',new['success']),('collision',new['collision']),
                          ('old_arrived',original['success']),('old_collision',original['collision'])]:
            row[key]+=int(value)
    totals.update(recovered_parent_ids=sorted(recovered),introduced_parent_ids=sorted(introduced),scenes=scenes)
    return totals


def train(arm,groups,old_head,budget,updates=200):
    if any(g['partition']!='fit' for g in groups):raise ValueError('fit parents only')
    torch.manual_seed(20261125)
    model = initialize(arm,groups,old_head)
    scalar = torch.cat([old.score_inputs(g['context'],g['frame']['names'],g['frame']['features'],True) for g in groups])
    sequence = torch.cat([g['sequence'] for g in groups])
    labels = torch.tensor([[o['hit_next_cycle'],o['collision']] for g in groups for o in g['outcomes']],dtype=torch.float32)
    weights = old.candidate_weights(groups)
    prevalence = (labels*weights[:,None]).sum(0)
    assert bool(((prevalence>0)&(prevalence<1)).all())
    anchors = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.Adam(model.parameters(),lr=.003)
    columns = [0,1] if arm=='bev_joint' else [1]
    history = []
    started = time.perf_counter()
    for update in range(1,updates+1):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        logits = model(scalar,sequence)
        bce = nn.functional.binary_cross_entropy_with_logits(logits,labels,
            pos_weight=(1-prevalence)/prevalence,reduction='none')
        loss = (bce[:,columns].mean(1)*weights).sum()+.01*sum(
            (p-a).square().mean() for p,a in zip(model.parameters(),anchors,strict=True))
        if not bool(torch.isfinite(loss)):raise ValueError('nonfinite candidate score loss')
        loss.backward()
        optimizer.step()
        if update%20==0 or update==updates:history.append(dict(update=update,loss=float(loss.detach())))
    return model.eval(),dict(updates=updates,history=history,training_seconds=time.perf_counter()-started,
        parameters=sum(p.numel() for p in model.parameters()),fit_parent_ids=sorted({g['parent_id'] for g in groups}))


def save_model(path,model,source):
    torch.save(dict(schema='candidate-sequence-score-v1',arm=model.arm,state=model.state_dict(),
        source_bank_sha256=base.digest(source/'B/bank.json'),trajectory_model_sha256=base.digest(base.POLICY)),path)


def load_model(path):
    record = torch.load(path,map_location='cpu',weights_only=True)
    assert record['schema']=='candidate-sequence-score-v1' and record['trajectory_model_sha256']==base.digest(base.POLICY)
    model = CandidateSequenceScore(record['arm'],record['state']['center'],record['state']['scale'])
    model.load_state_dict(record['state'])
    return model.eval()
