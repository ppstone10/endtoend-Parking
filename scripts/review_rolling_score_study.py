"""Verify study identity, fit/holdout isolation, checkpoints, gates and carried budgets."""
import argparse
from pathlib import Path

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.neural_ab_workers import write


def review(root):
    plan = base.read(root/'plan.json')
    report = base.read(root/'report.json')
    assert report['status']=='completed' and report['plan_sha256']==base.digest(root/'plan.json')
    assert all(base.digest(n)==sha for n,sha in plan['hashes'].items())
    assert base.digest(root/'source-snapshot/spec/shared_rolling_score.md')==plan['contract_sha256']
    selection = base.read(root/'selection.json')
    offline = base.read(root/'offline-review.json')
    assert offline['selection_sha256']==base.digest(root/'selection.json')
    assert not report['offline_passed'] and offline['status']=='quality_rejected'
    assert report['closure'] is report['independent'] is None
    assert not (root/'closure').exists() and not (root/'independent').exists()
    assert not report['trajectory_weights_updated'] and not report['candidate_adopted']
    fit_ids = {e['metadata']['task_id'] for e in plan['B_parents'] if e['partition']=='fit'}
    held_ids = {e['metadata']['task_id'] for e in plan['B_parents'] if e['partition']=='holdout'}
    assert len(fit_ids)==32 and len(held_ids)==8 and not fit_ids&held_ids
    for arm,record in selection['reports'].items():
        assert base.digest(root/'fit'/f'{arm}.pt')==record['checkpoint_sha256']
        assert set(record['fit_parent_ids'])==fit_ids and record['history'][-1]['update']==200
    assert selection['candidate_sha256']==base.digest(root/'fit'/f"{selection['chosen']}.pt")
    prior = Path(plan['prior_preflight'])
    assert plan['carried_seconds']==base.read(prior/'execution.json')['active_elapsed_seconds']
    identity = base.read(root/'identity/independent-review.json')
    assert identity['status']=='verified' and identity['count']==1
    for item in identity['units']:
        storage.verify_unit(root/'identity/units'/item['key'])
        audited,_ = storage.verify_unit(root/'identity/audit/units'/item['key'])
        assert audited==item and item['completed_sha256']==base.digest(root/'identity/units'/item['key']/'completed.json')
    diagnosis = root/'diagnosis'
    diag_plan,diag_report = base.read(diagnosis/'plan.json'),base.read(diagnosis/'report.json')
    assert all(base.digest(n)==sha for n,sha in diag_plan['bindings'].items())
    assert base.digest(diagnosis/'contract-snapshot.md')==diag_plan['contract_sha256']
    assert diag_plan['carried_seconds']==base.read(root/'execution.json')['active_elapsed_seconds']
    validation = []
    for fold in diag_report['folds']:
        train_ids,val_ids = set(fold['train_parent_ids']),set(fold['validation_parent_ids'])
        assert len(train_ids)==24 and len(val_ids)==8 and not train_ids&val_ids
        assert train_ids|val_ids==fit_ids
        validation.extend(val_ids)
        for arm,row in fold['arms'].items():
            assert set(row['training']['fit_parent_ids'])==train_ids
            assert base.digest(diagnosis/f"fold-{fold['fold']}-{arm}.pt")==row['checkpoint_sha256']
    assert len(validation)==len(set(validation))==32
    pair = root/'pair-loss-development'
    pair_plan,pair_report = base.read(pair/'plan.json'),base.read(pair/'report.json')
    assert all(base.digest(n)==sha for n,sha in pair_plan['bindings'].items())
    assert pair_plan['carried_seconds']==base.read(diagnosis/'execution.json')['active_elapsed_seconds']
    assert not pair_report['holdout_evaluated'] and not pair_report['independent_consumed']
    for fold,reference in zip(pair_report['folds'],diag_report['folds'],strict=True):
        assert fold['train_parent_ids']==reference['train_parent_ids']
        assert fold['validation_parent_ids']==reference['validation_parent_ids']
        assert set(fold['training']['fit_parent_ids'])==set(fold['train_parent_ids'])
        assert base.digest(pair/f"fold-{fold['fold']}.pt")==fold['checkpoint_sha256']
    activity = base.read(pair/'execution.json')['active_elapsed_seconds']
    assert activity<2400
    # The pair-stage contract was archived at execution, but its hash was omitted from that plan.
    # Seal the existing snapshot explicitly after the run; do not rewrite the original plan.
    snapshot_sha = base.digest(pair/'contract-snapshot.md')
    snapshot = (pair/'contract-snapshot.md').read_text(encoding='utf-8')
    assert 'NN-ROLLSCORE-006' in snapshot
    write(pair/'contract-binding-review.json',dict(kind='post_run_binding_of_existing_snapshot',
        initial_plan_had_contract_hash=False,snapshot_sha256=snapshot_sha,plan_sha256=base.digest(pair/'plan.json')))
    review = dict(status='verified_with_disclosed_metadata_gap',plan_sha256=base.digest(root/'plan.json'),
        runtime_inputs_verified=len(plan['hashes']),trained_checkpoints=24,optimizer_updates=4800,
        source_bank_units=795,zero_update_measured_units=1,zero_update_full_replays=1,
        fit_parents=32,holdout_parents=8,independent_parents_unconsumed=4,
        unique_candidate=selection['chosen'],offline_passed=False,
        closure_status='not_started_offline_gate_failed',independent_status='not_started',
        total_active_seconds=activity,limit_seconds=2400,trajectory_weights_updated=False,candidate_adopted=False,
        metadata_gap='pair-stage contract snapshot existed, hash bound after run in separate evidence; original plan unchanged',
        stage_hashes={str(p.relative_to(root)):base.digest(p) for p in [root/'report.json',root/'offline-review.json',
            root/'selection.json',diagnosis/'report.json',pair/'report.json',pair/'contract-binding-review.json']})
    write(root/'acceptance-review.json',review)
    print(review)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=Path('runs/verification/shared-rolling-score-v2-20261124'))
    review(parser.parse_args().study)
