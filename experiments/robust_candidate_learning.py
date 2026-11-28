"""Read audited future labels; compare hard and soft supervision on identical inputs."""
from pathlib import Path
from unittest.mock import patch

import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.neural_ab_workers import write
from experiments import candidate_sequence_study as stages
from experiments import candidate_preference_execution as runtime
from experiments.preference_probability_audit import CorrectedPreference
from training import candidate_sequence_fit as inputs
from training import candidate_preference as preference
from training import robust_candidate_preference as fitting
from sim import VehicleConfig


def load_groups(root,budget,*,preflight=False):
    plan=base.read(root/'plan.json')
    bank_path=root/('bank-preflight.json'if preflight else 'bank.json')
    bank=base.read(bank_path)
    assert bank['status']==('audited_subset'if preflight else 'audited')
    groups=inputs.load_fit_groups(Path(plan['source']),budget)
    original={(g['parent_id'],g['frame']['step']):g for g in fitting.first_middle(groups)}
    result=[]
    for record in bank['groups']:
        budget.check()
        group=original[(record['parent_id'],record['step'])]
        futures=[{o['head']:dict(success=o['success'],collision=o['collision'])for o in group['outcomes']}]
        for repeat in (1,2):
            future={}
            for name,reference in record['units'][str(repeat)].items():
                directory=Path(reference['directory'])
                assert base.digest(directory/'completed.json')==reference['completed_sha256']
                row,_=storage.verify_unit(directory)
                assert row['parent_id']==group['parent_id'] and row['intervention']['forced_head']==name
                assert row['frames'][0]==group['frame'] and row['future_rng']['seed']==record['seeds'][str(repeat)]
                proof_directory=Path(reference['audit_directory'])
                assert base.digest(proof_directory/'completed.json')==reference['audit_completed_sha256']
                proof,_=storage.verify_unit(proof_directory)
                assert proof['verified'] and proof['completed_sha256']==reference['completed_sha256']
                future[name]=dict(success=row['success'],collision=row['collision'])
            assert set(future)==set(group['frame']['names'])
            futures.append(future)
        result.append(dict(group,future_outcomes=futures))
    assert preflight or len(result)==64 and len({g['parent_id']for g in result})==32
    return result,groups


def save_model(path,model,report,groups,root):
    torch.save(dict(schema='robust-future-preference-v1',arm=report['arm'],state=model.state_dict(),
        class_weights=torch.tensor(report['class_weights']),fit_parent_ids=report['fit_parent_ids'],
        fit_queries=[(g['parent_id'],g['frame']['step'])for g in groups],
        trajectory_sha256=base.digest(base.POLICY),bank_sha256=base.digest(root/'bank.json')),path)


def load_model(path):
    record=torch.load(path,map_location='cpu',weights_only=True)
    assert record['schema']=='robust-future-preference-v1' and record['trajectory_sha256']==base.digest(base.POLICY)
    model=preference.CandidatePreference(record['state']['candidate.center'],record['state']['candidate.scale'])
    model.load_state_dict(record['state'])
    return CorrectedPreference(model.eval(),record['class_weights']).eval()


def eligible(soft,hard,baseline):
    return bool(soft['arrived']>=baseline['arrived']+4 and soft['arrived']>=hard['arrived']+2
        and len(soft['recovered_parent_ids'])>=2 and not soft['introduced_parent_ids']
        and all(v['arrived']>=v['old_arrived'] and v['collision']<=v['old_collision']for v in soft['scenes'].values()))


def stage_benefit(report):
    if not report:return False
    rows=[r for r in report['rows']if r['arm']=='new']
    m=report['metrics']
    return bool(len(rows)==m['parents']==12 and sum(r['success']for r in rows)>=11
        and not any(r['collision']for r in rows) and not m['introduced_collisions']
        and len(m['gains'])-len(m['losses'])>=3 and all(v['new']['success']>=v['old']['success']
            and v['new']['collision']<=v['old']['collision']for v in m['scenes'].values()))


def run(root,budget,verify):
    output=root/'learning'
    output.mkdir()
    plan=base.read(root/'plan.json')
    bank_sha=base.digest(root/'bank.json')
    groups,validation_all=load_groups(root,budget)
    assignment=plan['parent_folds']
    old_head=base.old.short.load_head(base.old.full.HEAD)
    folds=[]
    for fold in range(4):
        training=[g for g in groups if assignment[g['parent_id']]!=fold]
        validation=[g for g in validation_all if assignment[g['parent_id']]==fold]
        assert len(training)==48 and len({g['parent_id']for g in training})==24
        assert len(validation)==32 and len({g['parent_id']for g in validation})==8
        arms={}
        for arm in ('hard','soft'):
            model,report=fitting.train(training,old_head,budget,arm)
            path=output/f'fold-{fold}-{arm}.pt'
            save_model(path,model,report,training,root)
            metrics=preference.metrics(load_model(path),validation)
            arms[arm]=dict(training=report,metrics=metrics,checkpoint_sha256=base.digest(path))
            print(f"ROBUST CV {fold} {arm}: {metrics['arrived']}/{metrics['collision']} introduced={metrics['introduced']}",flush=True)
        folds.append(dict(fold=fold,arms=arms,validation_parent_ids=sorted({g['parent_id']for g in validation})))
        write(output/f'fold-{fold}-review.json',folds[-1])
        verify()
        assert base.digest(root/'bank.json')==bank_sha
    totals={arm:stages.aggregate([f['arms'][arm]['metrics']for f in folds])for arm in ('hard','soft')}
    baseline=inputs.old.selection_metrics(None,validation_all)
    passed=eligible(totals['soft'],totals['hard'],baseline)
    candidate=None
    if passed:
        model,report=fitting.train(groups,old_head,budget,'soft')
        candidate=output/'candidate.pt'
        save_model(candidate,model,report,groups,root)
        write(output/'full-fit.json',report)
    write(output/'selection.json',dict(eligible=passed,unique_candidate='soft',totals=totals,baseline=baseline,
        folds=folds,candidate_sha256=base.digest(candidate)if candidate else None,bank_sha256=bank_sha))
    confirmation=None
    if passed:
        # Collection's delayed RNG patch has exited; the online protocol stays original.
        from experiments import shared_selection_cache as cache
        from experiments.candidate_future_rng import ORIGINAL_NEXT
        assert cache.CachedTrainingSource.next_trajectory is ORIGINAL_NEXT
        score=load_model(candidate)
        bindings={str(p.resolve()):base.digest(p)for p in (candidate,output/'selection.json')}
        write(output/'runtime-bindings.json',bindings)
        def verify_runtime():
            verify()
            assert all(base.digest(n)==sha for n,sha in bindings.items())
        actors,vehicle=base.Models(plan['protocol']),VehicleConfig(**plan['vehicle'])
        with patch.object(stages,'execution',runtime):
            confirmation=stages.evaluate(Path(plan['source']),root,plan,plan['B_confirmation'],score,
                actors,vehicle,budget,verify_runtime,'fresh-normal')
    verify()
    assert base.digest(root/'bank.json')==bank_sha
    result=dict(status='completed',cv_passed=passed,confirmation=confirmation,stage_benefit=stage_benefit(confirmation),
        candidate_adopted=False,formal_overall_target_proven=False)
    write(output/'report.json',result)
    return result
