"""Read-only fit-domain failure attribution after the frozen growth pipeline completes."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
from pathlib import Path
import time

import numpy as np

from experiments import exploration_store as storage
from experiments import shared_planner_benefit as base
from experiments.neural_ab_workers import write
from training.shared_planner_data import parent_partition


def outcome_type(outcome):
    if outcome['success'] and outcome['collision']:
        raise ValueError('success and collision must be mutually exclusive')
    return 'arrived' if outcome['success'] else 'collision' if outcome['collision'] else 'nonarrival_without_collision'


def summarize(groups,baselines):
    """Oracle means observed single-intervention recovery, never a deployable selector."""
    by_parent=defaultdict(list)
    transitions=Counter()
    unsafe_ties=0
    mismatches=[]
    query_coverage=Counter()
    for group in groups:
        if group['partition']!='fit':raise ValueError('diagnostic accepts fit groups only')
        parent=group['parent_id']
        frame=group['frame']
        outcomes={o['head']:o for o in group['outcomes']}
        original=outcomes[frame['selected']]
        names=frame['names']
        features=np.asarray(frame['features'])
        original_index=names.index(frame['selected'])
        eligible=[name for i,name in enumerate(names) if i==original_index
            or features[i,9]>=max(.08,.3*features[original_index,9])]
        by_parent[parent].append((group,eligible))
        if (original['success'],original['collision'])!=(baselines[parent]['success'],baselines[parent]['collision']):
            mismatches.append(dict(parent_id=parent,step=frame['step']))
        query_coverage['queries']+=1
        query_coverage['original_arrived']+=int(original['success'])
        query_coverage['any_observed_candidate_arrived']+=int(any(o['success'] for o in outcomes.values()))
        query_coverage['any_eligible_candidate_arrived']+=int(any(outcomes[n]['success'] for n in eligible))
        for name in eligible:
            if name==frame['selected']:continue
            alternative=outcomes[name]
            transitions[outcome_type(original)+'->'+outcome_type(alternative)]+=1
            unsafe_ties+=int(not original['success'] and not alternative['success']
                and not original['collision'] and alternative['collision'])
    if set(by_parent)!=set(baselines):raise ValueError('parent denominator differs from baseline denominator')
    rows=[]
    for parent,parent_groups in sorted(by_parent.items()):
        baseline=baselines[parent]
        raw_recoverable=any(o['success'] for g,_ in parent_groups for o in g['outcomes'])
        eligible_recoverable=any(o['success'] for g,eligible in parent_groups for o in g['outcomes']
            if o['head'] in eligible)
        category=('baseline_arrived' if baseline['success'] else 'eligible_one_intervention_recovery_observed'
            if eligible_recoverable else 'recovery_only_in_movement_filtered_candidates' if raw_recoverable
            else 'no_observed_one_intervention_recovery')
        rows.append(dict(parent_id=parent,scene=baseline['scene'],baseline=outcome_type(baseline),category=category,
            queries=len(parent_groups)))
    scenes={scene:dict(Counter(r['category'] for r in rows if r['scene']==scene)) for scene in sorted({r['scene'] for r in rows})}
    return dict(parents=len(rows),queries=len(groups),categories=dict(Counter(r['category'] for r in rows)),
        baseline_outcomes=dict(Counter(r['baseline'] for r in rows)),query_coverage=dict(query_coverage),
        eligible_alternative_transitions=dict(transitions),collision_deteriorations_labeled_tie=unsafe_ties,
        original_branch_baseline_mismatches=mismatches,scenes=scenes,rows=rows)


def run(primary,output):
    started=time.perf_counter()
    assert base.read(primary/'pipeline-report.json')['status']=='completed'
    assert not output.exists(), 'preserve prior diagnostic, no automatic overwrite'
    main=base.read(primary/'plan.json')
    banks=[Path(main['source']),primary/'shard-1',primary/'shard-2']
    paths=[Path(__file__),primary/'plan.json',primary/'pipeline-report.json']
    paths += [b/n for b in banks for n in ('plan.json','B/bank.json','B/independent-review.json','completion.json')]
    hashes={**main['hashes'],**{str(p.resolve()):base.digest(p) for p in paths}}
    all_groups,baselines,cohorts=[],{},{}
    for cohort,bank_root in zip(('old32','new32a','new32b'),banks,strict=True):
        bank=base.read(bank_root/'B/bank.json')
        audit=base.read(bank_root/'B/independent-review.json')
        completed=base.read(bank_root/'completion.json')
        assert bank['status']==completed['status']=='audited' and audit['status']=='verified'
        assert bank['count']==audit['count']==completed['units']
        assert base.digest(bank_root/'B/bank.json')==audit['bank_sha256']==completed['bank_sha256']
        groups=[g for g in bank['groups'] if g['partition']=='fit']
        assert len({g['parent_id'] for g in groups})==32
        local={}
        for group in groups:
            parent=group['parent_id']
            assert parent_partition(parent)=='fit'
            if parent in local:continue
            unit=bank_root/'B/units'/f"parent-{group['index']}-baseline"
            row,_=storage.verify_unit(unit)
            assert row['parent_id']==parent
            hashes[str((unit/'completed.json').resolve())]=base.digest(unit/'completed.json')
            local[parent]={k:row[k] for k in ('success','collision','scene')}
        assert not set(baselines)&set(local)
        cohorts[cohort]=summarize(groups,local)
        all_groups.extend(groups)
        baselines.update(local)
    assert len(baselines)==96
    report=summarize(all_groups,baselines)
    assert all(base.digest(n)==sha for n,sha in hashes.items())
    output.mkdir()
    write(output/'plan.json',dict(schema='candidate-growth-fit-diagnostic-v1',hashes=hashes,
        fit_only=True,holdout_metrics_read=False,training=False,control_executed=False))
    write(output/'report.json',dict(status='verified' if not report['original_branch_baseline_mismatches'] else 'needs_investigation',
        combined=report,cohorts=cohorts,active_seconds=time.perf_counter()-started,
        limits='Observed one-time intervention plus original-B continuation; not full-policy feasibility or a reachable-path proof.'))
    print(f"FIT DIAGNOSTIC {report['parents']} parents: {report['categories']}",flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',type=Path,default=Path('runs/verification/candidate-score-growth-20261125'))
    parser.add_argument('--output',type=Path,default=Path('runs/verification/candidate-growth-fit-diagnostic-20261125'))
    args=parser.parse_args()
    run(args.primary,args.output)
