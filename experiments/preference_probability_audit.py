"""One read-only inverse-class-weight diagnostic on existing development folds."""
import argparse
from pathlib import Path
import shutil
import time

import torch
from torch import nn

from experiments import shared_planner_benefit as base
from experiments.neural_ab_workers import write
from experiments.candidate_sequence_study import aggregate
from training import candidate_sequence_fit as inputs
from training import candidate_preference as preference


def corrected_probabilities(logits,weights):
    if weights.shape!=(3,) or not bool(torch.isfinite(weights).all() and (weights>0).all()):
        raise ValueError('invalid training class weights')
    return (logits-weights.log()).softmax(-1)


class CorrectedPreference(nn.Module):
    def __init__(self,model,weights):
        super().__init__()
        self.model=model
        self.register_buffer('log_weights',weights.log().clone())

    def forward(self,*args):return self.model(*args)-self.log_weights

    choose=preference.CandidatePreference.choose


def run(source,output):
    started=time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan=base.read(source/'plan.json')
    assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
    original=base.read(source/'selection.json')
    output.mkdir(exist_ok=False)
    files=[Path(__file__),source/'plan.json',source/'selection.json']+[source/f'fold-{i}.pt' for i in range(4)]
    hashes={**plan['hashes'],**{str(p.resolve()):base.digest(p) for p in files}}
    contract=Path('spec/preference_probability_audit.md')
    shutil.copyfile(contract,output/'contract-snapshot.md')
    write(output/'plan.json',dict(schema='preference-probability-audit-v1',hashes=hashes,
        contract_sha256=base.digest(contract),correction='logits-log(training_class_weights)',
        training=False,old_holdout_read=False,new_holdout_read=False,formal_pipeline_unchanged=True))
    budget=base.old.RunBudget(output,120,used=time.perf_counter()-started)
    try:
        groups=inputs.load_fit_groups(Path(plan['source']),budget)
        raw_metrics,corrected_metrics,records=[],[],[]
        for fold in original['folds']:
            training=[g for g in groups if g['parent_id'] in fold['train_parent_ids']]
            validation=[g for g in groups if g['parent_id'] in fold['validation_parent_ids']]
            _,_,labels,pair_weights=preference.pair_indices(training)
            assert torch.bincount(labels,minlength=3).tolist()==fold['training']['class_counts']
            frequency=torch.stack([pair_weights[labels==c].sum() for c in range(3)])
            weights=frequency.sum()/(3*frequency)
            checkpoint=torch.load(source/f"fold-{fold['fold']}.pt",map_location='cpu',weights_only=True)
            assert checkpoint['trajectory_sha256']==base.digest(base.POLICY)
            model=preference.CandidatePreference(checkpoint['state']['candidate.center'],checkpoint['state']['candidate.scale'])
            model.load_state_dict(checkpoint['state'])
            model.eval()
            raw=preference.metrics(model,validation)
            assert raw==fold['metrics'], 'cannot reproduce existing development predictions'
            corrected=preference.metrics(CorrectedPreference(model,weights).eval(),validation)
            raw_metrics.append(raw)
            corrected_metrics.append(corrected)
            records.append(dict(fold=fold['fold'],training_parent_ids=fold['train_parent_ids'],
                validation_parent_ids=fold['validation_parent_ids'],weights=weights.tolist(),raw=raw,corrected=corrected))
        assert all(base.digest(n)==sha for n,sha in hashes.items())
        assert base.digest(output/'contract-snapshot.md')==base.digest(contract)
        write(output/'report.json',dict(status='verified_read_only_diagnostic',raw=aggregate(raw_metrics),
            corrected=aggregate(corrected_metrics),folds=records,active_seconds=time.perf_counter()-started,
            training=False,old_holdout_read=False,new_holdout_read=False,formal_pipeline_changed=False,candidate_adopted=False))
    finally:budget.save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('runs/verification/candidate-preference-exploration-20261125'))
    parser.add_argument('--output',type=Path,default=Path('runs/verification/preference-probability-audit-20261125'))
    args=parser.parse_args()
    run(args.source,args.output)
