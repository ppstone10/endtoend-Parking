"""Read-only acceptance of this frozen bank; no model fitting or new simulation."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=Path('runs/verification/shared-selection-expanded-20261124'))
ROOT = parser.parse_args().output.resolve()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unit(directory):
    record = read(directory / 'completed.json')
    assert record['status'] == 'completed'
    assert record['payload_path'] in record['files']
    for relative, sha in record['files'].items():
        target = (directory / relative).resolve()
        assert target.is_relative_to(directory.resolve())
        assert digest(target) == sha, target
    return record


def summarize(groups):
    outcomes = [(g, o) for g in groups for o in g['outcomes']]
    positive = {g['parent_id'] for g, o in outcomes if o['hit_next_cycle']}
    negative = {g['parent_id'] for g, o in outcomes if not o['hit_next_cycle']}
    recoveries, safe_recoveries, introduced, avoidable = set(), set(), set(), set()
    recovery_frames = 0
    selected = Counter()
    head = defaultdict(Counter)
    for g in groups:
        old = next(o for o in g['outcomes'] if o['head'] == g['frame']['selected'])
        selected.update(queries=1, success=int(old['success']), collision=int(old['collision']))
        if not old['success'] and any(o['success'] for o in g['outcomes']):
            recoveries.add(g['parent_id'])
            recovery_frames += 1
        if not old['success'] and any(o['success'] and o['reference_margin_free'] and o['endpoint_pose_supported'] for o in g['outcomes']):
            safe_recoveries.add(g['parent_id'])
        if old['collision'] and any(not o['collision'] for o in g['outcomes']):
            avoidable.add(g['parent_id'])
        if not old['collision'] and any(o['collision'] for o in g['outcomes']):
            introduced.add(g['parent_id'])
        for o in g['outcomes']:
            assert not (o['success'] and o['collision'])
            assert not o['hit_next_cycle'] or o['collision']
            head[o['head']].update(candidates=1, success=int(o['success']), collision=int(o['collision']),
                near_collision=int(o['hit_next_cycle']), reference_margin_free=int(o['reference_margin_free']),
                endpoint_supported=int(o['endpoint_pose_supported']),
                successful_qualified_reference=int(o['success'] and o['reference_margin_free'] and o['endpoint_pose_supported']))
    return dict(parents=len({g['parent_id'] for g in groups}), queries=len(groups), candidates=len(outcomes),
        near_collision_positive=sum(o['hit_next_cycle'] for _, o in outcomes),
        near_collision_positive_parent_ids=sorted(positive), near_collision_negative_parent_count=len(negative),
        both_class_parent_count=len(positive & negative),
        future_collision=sum(o['collision'] for _, o in outcomes),
        future_collision_without_near_contact=sum(o['collision'] and not o['hit_next_cycle'] for _, o in outcomes),
        recovery_parent_ids=sorted(recoveries), recovery_frames=recovery_frames,
        recovery_with_qualified_reference_parent_ids=sorted(safe_recoveries),
        avoidable_collision_parent_ids=sorted(avoidable), unsafe_alternative_parent_ids=sorted(introduced),
        selected=dict(selected), by_head={k:dict(v) for k,v in sorted(head.items())})


def main():
    from training.shared_planner_data import parent_partition

    torch.set_num_threads(1)
    plan, bank = read(ROOT/'plan.json'), read(ROOT/'B/bank.json')
    complete, audit = read(ROOT/'completion.json'), read(ROOT/'B/independent-review.json')
    assert digest(ROOT/'plan.json') == '20fd250e85e2dc9372ecab2132b7b9c157769809d5a7d548a17a5ccd6762994d'
    assert all(digest(Path(p)) == sha for p,sha in plan['hashes'].items())
    assert all(digest(ROOT/'source-snapshot'/Path(p).relative_to(Path.cwd())) == sha for p,sha in plan['contracts'].items())
    assert bank['schema'] == 'shared-selection-rolling-bank-v2'
    assert bank['status'] == complete['status'] == 'audited' and audit['status'] == 'verified'
    assert bank['plan_sha256'] == audit['plan_sha256'] == digest(ROOT/'plan.json')
    assert complete['bank_sha256'] == audit['bank_sha256'] == digest(ROOT/'B/bank.json')
    assert complete['review_sha256'] == digest(ROOT/'B/independent-review.json')
    assert audit['input_cache_verified'] and not complete['training_started'] and not complete['S9_read']
    entries = {e['metadata']['task_id']:e for e in plan['B_parents']}
    assert len(entries) == len(bank['parents']) == 40 and set(bank['parents']) == set(entries)
    assert all(e['partition'] == parent_partition(p) for p, e in entries.items())
    reserved = {e['metadata']['task_id'] for e in plan['B_independent']}
    excluded = set(read(ROOT/'excluded-parent-ids.json'))
    assert len(reserved) == 4 and not set(entries) & (reserved | excluded)
    assert not any((ROOT/'B/units'/f"parent-{e['index']}-baseline").exists() for e in plan['B_independent'])
    expected = {f"parent-{e['index']}-baseline" for e in entries.values()}
    by_parent = defaultdict(list)
    for g in bank['groups']:
        entry = entries[g['parent_id']]
        assert g['index'] == entry['index'] and g['partition'] == entry['partition']
        assert [o['head'] for o in g['outcomes']] == g['frame']['names']
        assert len(g['outcomes']) == len(set(o['key'] for o in g['outcomes']))
        assert g['input_cache_unit'] == g['outcomes'][0]['key']
        expected.update(o['key'] for o in g['outcomes'])
        by_parent[g['parent_id']].append(g)
    actual = {p.name for p in (ROOT/'B/units').iterdir() if (p/'completed.json').exists()}
    assert actual == expected
    assert bank['count'] == audit['count'] == complete['units'] == len(expected)
    assert complete['frames'] == len(bank['groups'])
    assert len(audit['units']) == len({u['key'] for u in audit['units']}) == len(expected)
    assert {u['key'] for u in audit['units']} == expected
    transitions = 0
    for evidence in audit['units']:
        key = evidence['key']
        unit(ROOT/'B/units'/key)
        audited = unit(ROOT/'B/audit/units'/key)
        assert evidence['verified']
        assert evidence['completed_sha256'] == digest(ROOT/'B/units'/key/'completed.json')
        payload = torch.load(ROOT/'B/audit/units'/key/audited['payload_path'], map_location='cpu', weights_only=False)
        assert payload == evidence
        transitions += evidence['transitions']
    assert transitions == audit['transitions']
    baselines = []
    moments = defaultdict(list)
    for parent, entry in entries.items():
        directory = ROOT/'B/units'/f"parent-{entry['index']}-baseline"
        manifest = read(directory/'completed.json')
        row = torch.load(directory/manifest['payload_path'],map_location='cpu',weights_only=False)
        assert row['parent_id'] == parent
        all_steps = [f['step'] for f in row['frames']]
        times = dict(first=all_steps[0], middle=all_steps[len(all_steps)//2], third_last=all_steps[max(0,len(all_steps)-3)], last=all_steps[-1])
        assert set(times.values()) == {g['frame']['step'] for g in by_parent[parent]}
        assert len(by_parent[parent]) == len(set(times.values()))
        assert set(row['input_cache']) == set(times.values())
        for g in by_parent[parent]:
            assert g['frame'] == next(f for f in row['frames'] if f['step'] == g['frame']['step'])
            old = next(o for o in g['outcomes'] if o['head'] == g['frame']['selected'])
            assert old['success'] == row['success'] and old['collision'] == row['collision']
            for name, step in times.items():
                if g['frame']['step'] == step: moments[(entry['partition'],name)].append(g)
        baselines.append({k:row[k] for k in ['parent_id','scene','success','collision','steps','failure','tracking_rmse_m','final_pos_err','final_yaw_err','margin_steps']})
    partitions = {p:summarize([g for g in bank['groups'] if g['partition']==p]) for p in ('fit','holdout')}
    assert partitions['fit']['parents']==32 and partitions['holdout']['parents']==8
    near_ready = len(partitions['fit']['near_collision_positive_parent_ids'])>=8 and len(partitions['holdout']['near_collision_positive_parent_ids'])>=4
    result = dict(status='verified', plan_sha256=digest(ROOT/'plan.json'),bank_sha256=digest(ROOT/'B/bank.json'),
        audit_sha256=digest(ROOT/'B/independent-review.json'),runtime_inputs_verified=len(plan['hashes']),
        parents=40,reserved_independent_parents_unconsumed=4,units=len(expected),full_replays=len(expected),
        transitions=transitions,partitions=partitions,near_contact_training_coverage_passed=near_ready,
        by_scene_partition={f'{p}/{scene}':summarize([g for g in bank['groups'] if g['partition']==p and entries[g['parent_id']]['metadata']['scene_name']==scene])
            for p in ('fit','holdout') for scene in sorted({e['metadata']['scene_name'] for e in entries.values()})},
        query_moments={f'{p}/{name}':summarize(groups) for (p,name),groups in sorted(moments.items())},
        moment_groups_may_overlap_when_query_steps_deduplicate=True,baselines=baselines,
        baseline_summary=dict(parents=40,success=sum(r['success'] for r in baselines),collision=sum(r['collision'] for r in baselines),
            tracking_rmse_mean_m=float(np.mean([r['tracking_rmse_m'] for r in baselines]))),
        training_started=False,candidate_adopted=False,dynamic_events_injected=False,full_stopped_parking_acceptance=False)
    (ROOT/'acceptance-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','parents','units','transitions','near_contact_training_coverage_passed','baseline_summary']},ensure_ascii=False))


if __name__ == '__main__':
    main()
