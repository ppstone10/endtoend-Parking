"""独立重算控制过滤的分母、配对转移与占据准入，不运行新回合。"""

import argparse
from collections import Counter
from pathlib import Path

from experiments import portfolio_occupancy_study as study
from experiments import portfolio_selection_full as full
from experiments import reflected_prediction_study as paired
from experiments.exploration_store import verify_unit
from training.reporting import atomic_write_json


def audit(output, screen=None):
    plan, report = paired.read(output / 'plan.json'), paired.read(output / 'report.json')
    if report['status'] != 'completed' or report['hashes'] != plan['hashes']:
        raise ValueError('需要同身份完整报告')
    study.attribution.verify_hashes(plan['hashes'])
    baseline = full.by_index(paired.read(study.BASE / 'report.json')['episodes'])
    rows = full.by_index(report['episodes'])
    if list(rows) != plan['indices'] or len(list((output / 'units').glob('task-*/completed.json'))) != len(rows):
        raise ValueError('单元分母错误')
    outcomes, transitions, counts = Counter(), Counter(), Counter()
    gained, lost = [], []
    scenes = {}
    for i, row in rows.items():
        restored = verify_unit(output / 'units' / f'task-{i}')
        if restored is None or restored[0] != row or row['meta'] != baseline[i]['meta']:
            raise ValueError(f'任务或完成单元错误：{i}')
        before, after = baseline[i]['failure'] or 'success', row['failure'] or 'success'
        outcomes[after] += 1; transitions[f'{before}->{after}'] += 1
        if row['success'] and not baseline[i]['success']: gained.append(i)
        if baseline[i]['success'] and not row['success']: lost.append(i)
        scene = scenes.setdefault(row['meta']['scene_name'], dict(count=0, arrived=0, collision=0))
        scene['count'] += 1; scene['arrived'] += row['success']; scene['collision'] += row['collision']
        events, counter = row['filter_events'], row['filter_counts']
        if len(events) != counter.get('triggered', 0) or counter.get('solves', 0) > row['steps']:
            raise ValueError('控制过滤计数错误')
        if sum(counter.get(k, 0) for k in ('sample','warm_start','zero','constant')) != len(events):
            raise ValueError('选择计数错误')
        for event in events:
            if event['selected_gap'] < event['threshold'] - 1e-10 or event['nominal_gap'] >= event['threshold'] - 1e-10:
                raise ValueError('过滤选择没有满足其声明准入')
        counts.update(counter)
    if report['outcomes'] != dict(outcomes) or report['transitions'] != dict(transitions) or report['comparison']['gained'] != gained or report['comparison']['lost'] != lost or report['filter_counts'] != dict(counts):
        raise ValueError('汇总与逐任务不一致')
    if screen:
        old_plan, old = paired.read(screen / 'plan.json'), paired.read(screen / 'report.json')
        if old_plan['hashes'] != plan['hashes'] or old_plan['filter_steps'] != plan['filter_steps'] or old_plan['seed'] != plan['seed']:
            raise ValueError('保护面板协议不一致')
        for i, row in full.by_index(old['episodes']).items():
            for key in (*full.OUTCOME_KEYS, 'mpc_search', 'filter_counts', 'filter_events'):
                if rows[i][key] != row[key]:
                    raise ValueError(f'保护面板未精确复现：{i} {key}')
    result = dict(status='passed', denominator=len(rows), gained=gained, lost=lost,
                  outcomes=dict(outcomes), scene_outcomes=scenes, filter_counts=dict(counts),
                  frozen_files=len(plan['hashes']), nominal_risk_preview_unchanged=True,
                  selected_horizon_steps=plan['filter_steps'], production_promoted=False)
    atomic_write_json(output / 'independent-review.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--screen', type=Path)
    args = parser.parse_args()
    audit(args.output, args.screen)
