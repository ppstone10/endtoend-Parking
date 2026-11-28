"""联结两条已审计工作线与计时窗口；不再次运行网络或重算总体采用结论。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments import shared_planner_benefit as base
from experiments.exploration_store import verify_unit
from experiments.neural_ab_workers import write


def review(root):
    plan = base.read(root / 'plan.json')
    schedule = base.read(root / 'report.json')
    assert schedule['status'] == 'completed'
    assert schedule['plan_sha256'] == base.digest(root / 'plan.json')
    resolved = []
    for name, sha in plan['hashes'].items():
        current = Path(name)
        snapshot = root / 'source-snapshot' / current.relative_to(Path.cwd())
        if current.is_file() and base.digest(current) == sha:
            continue
        assert snapshot.is_file() and base.digest(snapshot) == sha, name
        resolved.append(name)
    functional = schedule['functional_processes']
    timed = schedule['timing_process']
    assert {e['track'] for e in functional} == {'A', 'B'}
    assert len({e['pid'] for e in functional}) == 2
    assert all(e['exit_code'] == 0 for e in (*functional, *timed))
    assert len(timed) == 1 and timed[0]['track'] == 'timing'
    overlap = min(e['end_seconds'] for e in functional) - max(e['start_seconds'] for e in functional)
    assert overlap > 0
    assert timed[0]['start_seconds'] >= max(e['end_seconds'] for e in functional)
    source = Path(plan['source'])
    source_audit = base.read(source / 'independent-review.json')
    assert source_audit['status'] == 'verified' and source_audit['report_sha256'] == base.digest(source / 'report.json')
    source_units = {r['key']: r['completed_sha256'] for r in source_audit['units']}
    a_results, frames, baselines = [], defaultdict(list), {}
    bound = {}
    transitions = 0
    for track in ('A', 'B'):
        report_path = root / track / 'report.json'
        report = base.read(report_path)
        audit = base.read(root / track / 'independent-review.json')
        assert report['count'] == audit['count'] == len(plan['work'][track])
        assert audit['status'] == 'verified' and audit['report_sha256'] == base.digest(report_path)
        assert audit['plan_sha256'] == base.digest(root / 'plan.json')
        audit_rows = {r['key']: r for r in audit['rows']}
        for item in plan['work'][track]:
            unit = root / track / 'units' / item['key']
            row, _ = verify_unit(unit)
            assert audit_rows[item['key']]['completed_sha256'] == base.digest(unit / 'completed.json')
            transitions += row['steps']
            source_key = base.key_for(item['entry'], item['seed'], track)
            source_unit = source / 'units' / source_key
            assert source_units[source_key] == base.digest(source_unit / 'completed.json')
            original, _ = verify_unit(source_unit)
            if track == 'A':
                phase = row['parking_completion']
                n = phase['driving_steps']
                np.testing.assert_array_equal(row['states'][:n + 1], original['states'])
                np.testing.assert_array_equal(row['commands'][:n], original['commands'])
                assert phase['pose_success'] == original['success']
                assert row['decisions'] == original['decisions']
                a_results.append(dict(key=item['key'], driving_steps=n, completion_steps=phase['completion_steps'],
                    original_success=original['success'], complete=phase['complete'], collision=row['collision'],
                    margin_steps=row['margin_steps']))
            elif row['intervention'] is None:
                baselines[item['entry']['index']] = dict(collision=row['collision'], success=row['success'], steps=row['steps'])
            else:
                event = row['intervention']
                query = next(q for q in original['decisions'] if q['step'] == event['step'])
                assert query['selected'] == event['original_head'] and query['global_sha256'] == event['original_sha256']
                np.testing.assert_array_equal(row['states'][:event['step'] + 1], original['states'][:event['step'] + 1])
                np.testing.assert_array_equal(row['commands'][:event['step']], original['commands'][:event['step']])
                frames[(item['entry']['index'], event['step'])].append((row, event))
        bound[str(report_path)] = base.digest(report_path)
        bound[str(root / track / 'independent-review.json')] = base.digest(root / track / 'independent-review.json')
    b_results = []
    for (index, step), variants in sorted(frames.items()):
        assert {e['forced_head'] for _, e in variants} == set(base.NAMES) and len(variants) == 4
        reference = variants[0][1]
        for _, event in variants:
            for field in ('bev_sha256', 'state', 'goal', 'original_head', 'original_sha256', 'candidates'):
                assert event[field] == reference[field], (index, step, field)
        b_results.append(dict(index=index, step=step, original_head=reference['original_head'],
            baseline=baselines[index], rescued_heads=[e['forced_head'] for r, e in variants if r['success']],
            outcomes={e['forced_head']: dict(success=r['success'], collision=r['collision'], steps=r['steps'],
                hit_next_cycle=bool(r['collision'] and r['steps'] - step <= 10)) for r, e in variants},
            candidate_support={n: {k: v for k, v in c.items() if k in
                ('sha256', 'reference_margin_free', 'endpoint_pose_supported')} for n, c in reference['candidates'].items()}))
    timing = base.read(root / 'timing/report.json')
    assert schedule['timing_report_sha256'] == base.digest(root / 'timing/report.json')
    repetitions = 1 if plan['preflight'] else 2
    assert timing['count'] == len(timing['rows']) == 2 * repetitions * len(plan['timing_tasks'])
    identities = Counter((r['index'], r['repeat'], r['arm']) for r in timing['rows'])
    assert identities == Counter((t['index'], repeat, arm) for t in plan['timing_tasks']
        for repeat in range(repetitions) for arm in ('A', 'B'))
    cursor = 0
    for repeat in range(repetitions):
        for i, task in enumerate(plan['timing_tasks']):
            order = ['A', 'B'] if (i + repeat) % 2 == 0 else ['B', 'A']
            pair = timing['rows'][cursor:cursor + 2]
            assert [r['arm'] for r in pair] == order
            assert all(r['index'] == task['index'] and r['success'] and not r['collision'] for r in pair)
            cursor += 2
    a_mean = timing['metrics']['A']['episode_equal_mean_planning_ms']
    b_mean = timing['metrics']['B']['episode_equal_mean_planning_ms']
    result = dict(status='verified', diagnostic_only=True, functional_counts={t: len(plan['work'][t]) for t in ('A', 'B')},
        replayed_full_episodes=sum(len(v) for v in plan['work'].values()), verified_transitions=transitions,
        A=a_results, B=b_results, timing_metrics=timing['metrics'], timing_measured_episodes=timing['count'],
        timing_warmup_episodes=len(timing['warmup_excluded']),
        B_local_mean_planning_reduction=1 - b_mean / a_mean,
        functional_overlap_seconds=overlap, controlled_timing_overlap_seconds=0.,
        scope='known consumed development tasks, no global rate or independent generalization claim',
        baseline_hit_next_cycle_interpretable=False,
        baseline_field_note='raw v1 baseline has no intervention window; ignore its hit_next_cycle, use branch-only outcomes here',
        resolved_execution_snapshots=resolved, plan_sha256=base.digest(root / 'plan.json'),
        schedule_sha256=base.digest(root / 'report.json'), evidence_sha256=bound,
        reviewer_sha256=base.digest(Path(__file__)), B_current_weights_adopted=False, S9_read=False)
    write(root / 'acceptance-review.json', result)
    write(root / 'A-mainline-manifest.json', dict(schema='a-mainline-completion-pilot-v1',
        role='main_research_line', integrated_completion_pilot='verified', pilot_count=len(a_results),
        full_evaluation_panel_completed=False, dynamic_obstacles='pending', final_candidate_freeze='pending',
        all_regions_safety='not_passed', S9_read=False, default_engine_changed=False,
        evidence_sha256={str(root / 'acceptance-review.json'): base.digest(root / 'acceptance-review.json')}))
    print({k: v for k, v in result.items() if k not in ('A', 'B', 'evidence_sha256', 'timing_metrics', 'resolved_execution_snapshots')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    review(parser.parse_args().output)
