"""Fit-only supervision of frozen neural candidates from an audited rolling bank."""
from collections import Counter, defaultdict

import numpy as np
import torch
from torch import nn

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments import shared_selection_cache as cache


ARMS = ('short_full', 'context_near', 'context_full', 'context_joint')
HEADS = (*base.NAMES, 'previous')


def score_inputs(context, names, features, use_context):
    features = np.asarray(features, dtype=np.float32)
    if features.shape != (len(names), 13) or len(set(names)) != len(names):
        raise ValueError('invalid candidate feature schema')
    if not all(name in HEADS for name in names):
        raise ValueError('unknown neural head')
    if use_context:
        context = np.asarray(context, dtype=np.float32)
        if context.shape != (128,):
            raise ValueError('context must be the current shared 128-vector')
        identity = np.eye(len(HEADS), dtype=np.float32)[[HEADS.index(n) for n in names]]
        features = np.concatenate((features, np.tile(context, (len(names), 1)), identity), axis=1)
    if not np.isfinite(features).all():
        raise ValueError('nonfinite score inputs')
    return torch.from_numpy(features)


class RollingScore(nn.Module):
    def __init__(self, arm, center, scale):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.use_context = arm != 'short_full'
        self.register_buffer('center', center.clone())
        self.register_buffer('scale', scale.clone())
        self.net = nn.Sequential(nn.Linear(len(center), 24), nn.Tanh(), nn.Linear(24, 2))

    def forward(self, inputs):
        return self.net((inputs - self.center) / self.scale)

    @torch.no_grad()
    def risks(self, context, names, features):
        values = self(score_inputs(context, names, features, self.use_context)).sigmoid()
        target = self.arm.split('_')[1]
        result = values[:, 0] if target == 'near' else values[:, 1]
        if target == 'joint':
            result = values.max(dim=1).values
        return result.numpy()


def initialize_score(arm, groups, old_head):
    original, old_center, old_scale = old_head
    context = arm != 'short_full'
    values = torch.cat([score_inputs(g['context'], g['frame']['names'], g['frame']['features'], context) for g in groups])
    weights = candidate_weights(groups)
    center = (values * weights[:, None]).sum(0)
    scale = ((values - center).square() * weights[:, None]).sum(0).sqrt().clamp_min(1e-3)
    center[:13], scale[:13] = old_center, old_scale
    result = RollingScore(arm, center, scale)
    with torch.no_grad():
        result.net[0].weight.zero_()
        result.net[0].weight[:, :13].copy_(original[0].weight)
        result.net[0].bias.copy_(original[0].bias)
        result.net[2].weight.copy_(original[2].weight.expand(2, -1))
        result.net[2].bias.copy_(original[2].bias.expand(2))
    return result


def candidate_weights(groups):
    queries = Counter(g['parent_id'] for g in groups)
    values = [1 / (len(queries) * queries[g['parent_id']] * len(g['outcomes']))
              for g in groups for _ in g['outcomes']]
    return torch.tensor(values, dtype=torch.float32)


def load_groups(source, budget):
    bank = base.read(source/'B/bank.json')
    audit = base.read(source/'B/independent-review.json')
    acceptance = base.read(source/'acceptance-review.json')
    assert acceptance['status'] == 'verified' and acceptance['near_contact_training_coverage_passed']
    assert bank['status'] == 'audited' and bank['schema'] == 'shared-selection-rolling-bank-v2'
    assert base.digest(source/'B/bank.json') == audit['bank_sha256'] == acceptance['bank_sha256']
    evidence = {row['key']: row for row in audit['units']}
    assert len(evidence) == bank['count'] == 795
    for name, row in evidence.items():
        budget.check()
        assert row['completed_sha256'] == base.digest(source/'B/units'/name/'completed.json')
    groups = []
    for group in bank['groups']:
        budget.check()
        unit = source/'B/units'/group['input_cache_unit']
        payload, _ = storage.verify_unit(unit)
        assert payload['frames'][0] == group['frame']
        cache.verify_cache(payload)
        captured = payload['input_cache'][group['frame']['step']]
        groups.append(dict(group, context=captured['student_context'].copy()))
    assert len({g['parent_id'] for g in groups if g['partition']=='fit'}) == 32
    assert len({g['parent_id'] for g in groups if g['partition']=='holdout'}) == 8
    return groups


def choose_candidate(score, frame, context):
    features = np.asarray(frame['features'], dtype=np.float32)
    names = frame['names']
    risks = score.risks(context, names, features)
    selected = base.old.select(features[:4], risks[:4], .65, .35)
    if risks[0] >= .65 and selected == 0 and 'previous' in names:
        previous = names.index('previous')
        if base.old.select(features[[0, previous]], risks[[0, previous]], .65, .35) == 1:
            selected = previous
    return names[selected]


def selection_metrics(score, groups):
    counts = dict(queries=len(groups), arrived=0, collision=0, recovered=0, introduced=0, switches=0)
    recovered_parents, introduced_parents = set(), set()
    scenes = defaultdict(lambda: dict(arrived=0, collision=0, old_arrived=0, old_collision=0))
    for group in groups:
        old_name = group['frame']['selected']
        name = old_name if score is None else choose_candidate(score, group['frame'], group['context'])
        outcomes = {o['head']:o for o in group['outcomes']}
        old, new = outcomes[old_name], outcomes[name]
        counts['arrived'] += int(new['success'])
        counts['collision'] += int(new['collision'])
        counts['recovered'] += int(not old['success'] and new['success'])
        counts['introduced'] += int(not old['collision'] and new['collision'])
        counts['switches'] += int(name != old_name)
        if not old['success'] and new['success']: recovered_parents.add(group['parent_id'])
        if not old['collision'] and new['collision']: introduced_parents.add(group['parent_id'])
        scene = group['parent_id'].split('-')[0]
        for key, value in [('arrived',new['success']), ('collision',new['collision']),
                           ('old_arrived',old['success']), ('old_collision',old['collision'])]:
            scenes[scene][key] += int(value)
    return dict(counts, recovered_parent_ids=sorted(recovered_parents), introduced_parent_ids=sorted(introduced_parents),
                scenes=dict(scenes))


def screen_passed(candidate, original):
    return (candidate['arrived'] > original['arrived'] and candidate['collision'] <= original['collision']
        and not candidate['introduced_parent_ids'] and bool(candidate['recovered_parent_ids'])
        and all(v['arrived'] >= v['old_arrived'] and v['collision'] <= v['old_collision'] for v in candidate['scenes'].values()))


def train_score(arm, fit_groups, old_head, budget):
    if any(g['partition'] != 'fit' for g in fit_groups):
        raise ValueError('training only accepts fit parents')
    torch.manual_seed(20261124)
    score = initialize_score(arm, fit_groups, old_head)
    x = torch.cat([score_inputs(g['context'], g['frame']['names'], g['frame']['features'], score.use_context) for g in fit_groups])
    labels = torch.tensor([[o['hit_next_cycle'], o['collision']] for g in fit_groups for o in g['outcomes']], dtype=torch.float32)
    weights = candidate_weights(fit_groups)
    prevalence = (labels * weights[:, None]).sum(0)
    assert bool(((prevalence > 0) & (prevalence < 1)).all())
    positive_weight = (1 - prevalence) / prevalence
    anchors = [p.detach().clone() for p in score.parameters()]
    optimizer = torch.optim.Adam(score.parameters(), lr=.005)
    target = arm.split('_')[1]
    columns = [0] if target == 'near' else [1] if target == 'full' else [0, 1]
    history = []
    for update in range(1, 201):
        budget.check()
        optimizer.zero_grad(set_to_none=True)
        logits = score(x)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=positive_weight, reduction='none')
        loss = (bce[:, columns].mean(1) * weights).sum()
        loss = loss + .01 * sum((p-a).square().mean() for p,a in zip(score.parameters(),anchors,strict=True))
        if not bool(torch.isfinite(loss)): raise ValueError('nonfinite score loss')
        loss.backward()
        optimizer.step()
        if update % 20 == 0: history.append(dict(update=update, loss=float(loss.detach())))
    return score.eval(), dict(history=history, fit_candidates=len(x), positive_counts=labels.sum(0).tolist(),
        positive_weight=positive_weight.tolist(), parameters=sum(p.numel() for p in score.parameters()),
        fit_parent_ids=sorted({g['parent_id'] for g in fit_groups}))


def save_score(path, score, source):
    torch.save(dict(schema='rolling-score-v1', arm=score.arm, state=score.state_dict(),
        bank_sha256=base.digest(source/'B/bank.json'), shared_sha256=base.digest(base.POLICY)), path)


def load_score(path):
    record = torch.load(path, map_location='cpu', weights_only=True)
    assert record['schema'] == 'rolling-score-v1' and record['shared_sha256'] == base.digest(base.POLICY)
    score = RollingScore(record['arm'],record['state']['center'],record['state']['scale'])
    score.load_state_dict(record['state'])
    return score.eval()
