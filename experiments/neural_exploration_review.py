"""跨阶段联结审计：冻结版本、真实单元、活动继承及未采用结论。"""
from pathlib import Path
import sys

import torch

from experiments import shared_planner_benefit as base
from experiments import exploration_store as storage
from experiments.neural_ab_workers import write


ROOT=Path('runs/verification')
CURRENT={}


def resolved_input(root,name,sha):
    path=Path(name)
    if str(path) not in CURRENT:CURRENT[str(path)]=base.digest(path) if path.is_file() else None
    if CURRENT[str(path)]==sha:return 'current'
    visited=set()
    while root not in visited:
        visited.add(root)
        snapshot=root/'source-snapshot'/path.relative_to(Path.cwd())
        if snapshot.is_file() and base.digest(snapshot)==sha:return str(snapshot)
        plan=base.read(root/'plan.json')
        parent=plan.get('source')
        if not parent:break
        root=Path(parent).resolve()
        assert root.is_relative_to(Path.cwd())
        if not (root/'plan.json').is_file():break
    raise ValueError(f'无法解析冻结输入：{name}')


def verify_plan(root):
    plan=base.read(root/'plan.json')
    snapshots={name:resolved_input(root,name,sha) for name,sha in plan['hashes'].items()}
    for name,sha in plan.get('contracts',{}).items():snapshots[name]=resolved_input(root,name,sha)
    return dict(root=str(root),plan_sha256=base.digest(root/'plan.json'),inputs=len(snapshots),
                archived_inputs={n:p for n,p in snapshots.items() if p!='current'})


def verify_units(root,review_path):
    review=base.read(review_path)
    assert review['status']=='verified'
    for record in review['units']:
        unit=root/'units'/record['key']
        assert base.digest(unit/'completed.json')==record['completed_sha256']
        row,_=storage.verify_unit(unit)
        assert row['steps']==record['transitions']
    return dict(count=review['count'],transitions=sum(r['transitions'] for r in review['units']),
                review_sha256=base.digest(review_path))


def run():
    source=ROOT/'neural-dynamic-calibration-v2-20261124'
    extra=ROOT/'neural-exploration-extensions-20261124'
    probe=ROOT/'neural-dynamic-candidates-20261124'
    confidence=ROOT/'shared-selection-confidence-20261124'
    retained=ROOT/'neural-dynamic-retention-20261124'
    expanded=ROOT/'shared-selection-expanded-20261124'
    roots=[source,extra,extra/'A',extra/'B',probe,confidence,retained,expanded]
    inputs=[verify_plan(root) for root in roots]
    reviews=[verify_units(source/'A',source/'A/independent-review.json'),
             verify_units(source/'B',source/'B/independent-review.json'),
             verify_units(extra/'A',extra/'A/independent-review.json'),
             verify_units(probe,probe/'independent-review.json'),
             verify_units(retained,retained/'independent-review.json'),
             verify_units(expanded/'B',expanded/'B/independent-review-preflight.json')]
    assert [r['count'] for r in reviews]==[12,120,6,8,8,5]
    chain=[source/'activity.json',extra/'activity.json',probe/'activity.json',confidence/'activity.json',
           retained/'activity.json',expanded/'preflight-activity.json']
    activities=[base.read(p) for p in chain]
    assert activities[1]['events'][0]['end']==activities[0]['used_seconds']
    for index in range(2,len(chain)):
        assert abs(activities[index]['source_used_seconds']-activities[index-1]['used_seconds'])<1e-6
        assert activities[index]['source_activity_sha256']==base.digest(chain[index-1])
    assert activities[-1]['used_seconds']<=2400
    a=base.read(source/'A/report.json')['rows']
    metadata=[r for r in a if r['variant']=='metadata']
    early=[r for r in a if r['variant']=='early']
    assert len(metadata)==len(early)==4
    assert all(r['applied']['spawn_physical_overlap'] for r in metadata)
    assert sum(r['applied']['spawn_physical_overlap'] for r in early)==3
    assert all(not any(q['event_active'] for q in r['clock_queries']) for r in metadata+early)
    response=base.read(extra/'A/report.json')['rows']
    event_rows=[r for r in response if r['event_enabled']]
    assert len(event_rows)==4 and all(r['collision'] for r in event_rows)
    assert all(not r['applied']['spawn_physical_overlap'] for r in event_rows)
    assert all(any(q['changed_cells'] and q['changed_cells']>0 for q in r['clock_queries']) for r in event_rows)
    assert all(r['collision'] for r in base.read(probe/'report.json')['rows'])
    assert all(r['collision'] for r in base.read(retained/'report.json')['rows'])
    bank=base.read(source/'B/bank.json')
    assert len(set(bank['parents']))==8 and len(bank['groups'])==24
    bank_audit=base.read(source/'B/independent-review.json')
    assert bank_audit['bank_sha256']==base.digest(source/'B/bank.json')
    partitions={part:{g['parent_id'] for g in bank['groups'] if g['partition']==part} for part in ('fit','holdout')}
    assert len(partitions['fit'])==len(partitions['holdout'])==4
    assert not partitions['fit']&partitions['holdout']
    risk_reports=[base.read(source/'fit/report.json'),base.read(source/'fit-hidden/report.json'),base.read(extra/'B/fit/report.json')]
    assert all(r['status']=='quality_rejected' and r['trained'] for r in risk_reports)
    screening=base.read(confidence/'screening.json')
    assert not screening['screening_passed'] and screening['heldout_checks']==1
    assert screening['heldout_result']['introduced']==1
    readiness=base.read(expanded/'readiness.json')
    assert readiness['preflight_verified'] and not (expanded/'completion.json').exists()
    assert readiness['plan_sha256']==base.digest(expanded/'plan.json')
    expanded_bank=base.read(expanded/'B/bank-preflight.json')
    expanded_review=base.read(expanded/'B/independent-review-preflight.json')
    assert expanded_review['bank_sha256']==base.digest(expanded/'B/bank-preflight.json')
    assert expanded_review['input_cache_verified']
    cached,_=storage.verify_unit(expanded/'B/units/parent-1605-baseline')
    original,_=storage.verify_unit(source/'B/units/parent-1605-baseline')
    assert cached['frames']==original['frames']
    assert len(cached['input_cache'])==4
    result=dict(status='verified_bounded_exploration',major_performance_breakthrough=False,
        units=sum(r['count'] for r in reviews),full_replayed_units=sum(r['count'] for r in reviews),
        transitions=sum(r['transitions'] for r in reviews),used_seconds=activities[-1]['used_seconds'],
        plans=inputs,reviews=reviews,activity_chain=[dict(path=str(p),sha256=base.digest(p)) for p in chain],
        A=dict(metadata_spawn_overlaps=4,early_spawn_overlaps=3,early_cases_without_post_event_observation=4,
               valid_observed_event_cases=4,valid_observed_event_collisions=4,
               first_visible_forced_head_collisions=8,held_native_reference_collisions=8),
        B=dict(parents=8,queries=24,fit_parents=4,heldout_parents=4,
            risk_fit_rejected=3,confidence_screen=screening,near_fit_positive_count=1,near_fit_count=56),
        long_plan=dict(root=str(expanded),status='ready_pending_specific_hour_job_authorization',
            preflight_units=5,formal_started=False,bank_plan_sha256=base.digest(expanded/'plan.json')),
        environment=dict(python=sys.version.split()[0],torch=torch.__version__,device='cpu'),
        default_changed=False,S9_read=False,reviewer_sha256=base.digest(Path(__file__)))
    write(source/'exploration-review.json',result)
    print({k:v for k,v in result.items() if k not in ('plans','reviews','activity_chain','A','B','long_plan')},flush=True)


if __name__=='__main__':run()
