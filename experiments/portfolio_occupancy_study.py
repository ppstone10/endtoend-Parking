"""有界评估BEV控制过滤；原策略/产物不修改，各阶段显式启动。"""

import argparse
from collections import Counter
from pathlib import Path
import time
from unittest.mock import patch

import torch

from dataset import DatasetGenerator
from experiments import portfolio_cell_clear_recovery as recovery
from experiments import portfolio_continuation as replay
from experiments import portfolio_failure_attribution as attribution
from experiments import portfolio_preference_data as collection
from experiments import portfolio_selective_value as selective
from experiments import portfolio_selection_full as full
from experiments import portfolio_selection_study as short
from experiments import reflected_prediction_study as paired
from experiments.closed_loop_evaluation import load_dataset_manifest
from experiments.exploration_store import ExplorationStore, exploration_lock, verify_unit
from experiments.portfolio_occupancy_filter import OccupancyFilteredMPC
from sim import VehicleConfig
from training.reporting import atomic_write_json


BASE = full.ROOT / 'portfolio-cell-clear-full-20261120'
BUDGET_SECONDS = 2700


def summarize(baseline, rows, indices):
    summary = full.outcome_report(baseline, rows, indices)
    summary['filter_counts'] = dict(sum((Counter(r['filter_counts']) for r in rows), Counter()))
    summary['filter_intervened_episodes'] = sum(bool(r['filter_events']) for r in rows)
    summary['screen_passed'] = (not summary['comparison']['lost'] and
        summary['comparison']['success'] > summary['comparison']['baseline_success'] and
        summary['comparison']['collision'] < summary['comparison']['baseline_collision'] and
        not any(n for k, n in summary['outcomes'].items() if k not in ('success', 'collision')))
    return summary


def inputs():
    frozen = paired.read(BASE / 'plan.json')
    attribution.verify_hashes(frozen['hashes'])
    baseline = full.by_index(paired.read(BASE / 'report.json')['episodes'])
    if len(baseline) != 300 or sum(r['success'] for r in baseline.values()) != 283:
        raise ValueError('需要已验证283/17辅助恢复基线')
    for i, row in baseline.items():
        unit = verify_unit(BASE / 'units' / f'task-{i}')
        if unit is None or unit[0] != row:
            raise ValueError(f'辅助基线单元错误：{i}')
    paths = [Path(__file__), Path('experiments/portfolio_occupancy_filter.py'),
             BASE / 'plan.json', BASE / 'report.json', selective.PANEL,
             Path('spec/portfolio_occupancy_filter.md')]
    hashes = dict(frozen['hashes'])
    hashes.update({str(p.resolve()): short.sha256(p) for p in paths})
    # Spec is documentation; its evidence status may be updated after running.
    hashes.pop(str(Path('spec/portfolio_occupancy_filter.md').resolve()))
    return frozen['protocol'], baseline, hashes


def run(root, mode, prefix, seed):
    protocol, baseline, hashes = inputs()
    indices = {
        'smoke': [172, 184, 290, 293, 53],
        'screen': sorted(set(paired.read(selective.PANEL)['indices']) | {53}),
        'target': [i for i, r in baseline.items() if r['meta']['scene_name'] in
                   ('S4_dump_area', 'S8_weigh_station')],
        'full': list(range(300)),
    }[mode]
    if mode == 'full':
        screen = paired.read(root / f'screen-h{prefix}-s{seed}' / 'report.json')
        if screen['status'] != 'completed' or not screen['screen_passed'] or screen['hashes'] != hashes:
            raise ValueError('全量运行须先通过同身份保护面板')
    if mode == 'full' and seed != 0:
        raise ValueError('完整多种子评测需另行准备长任务，不自动扩张')
    root.mkdir(parents=True, exist_ok=True)
    output = root / f'{mode}-h{prefix}-s{seed}'
    output.mkdir(exist_ok=False)
    with exploration_lock(root):
        progress = root / 'execution.json'
        used = paired.read(progress)['active_elapsed_seconds'] if progress.exists() else 0.
        budget = full.EvaluationBudget(BUDGET_SECONDS, used, root)
        per_stage_limit = 180. if mode == 'smoke' else 1800.
        begin = time.perf_counter()
        def verify():
            if time.perf_counter() - begin >= per_stage_limit:
                raise TimeoutError('有界阶段预检已结束，不自动续跑')
            attribution.verify_hashes(hashes)
        store = ExplorationStore(output, verify, budget)
        plan = dict(task='T-155706', protocol=protocol, indices=indices, hashes=hashes,
                    mode=mode, filter_steps=prefix, seed=seed, budget_seconds=BUDGET_SECONDS)
        atomic_write_json(output / 'plan.json', plan)
        rows = []
        try:
            data_path = Path(protocol['data'])
            data, manifest = DatasetGenerator.load(data_path), load_dataset_manifest(data_path)
            vehicle = VehicleConfig(**manifest['vehicle_model'])
            _, models, head = collection.load_models(protocol)
            execution_protocol = dict(protocol, control_seed=protocol['control_seed'] + seed)
            for index in indices:
                def evaluate(_):
                    def build(**kwargs):
                        return OccupancyFilteredMPC(filter_steps=prefix, **kwargs)
                    with patch.object(selective.handoff, 'NominalPreviewMPC', new=build):
                        result, source, mpc, _goal = selective.execute(index, data, manifest, vehicle,
                            models, head, execution_protocol, budget, recovery.CellClearRecoverySource)
                    row = {k: getattr(result, k) for k in ('success', 'collision', 'failure', 'steps',
                                                         'final_pos_err', 'final_yaw_err')}
                    row.update(meta=baseline[index]['meta'], portfolio_counts=dict(source.counts),
                               mpc_search=dict(mpc.search_counts), selection_ms=source.call_ms,
                               filter_counts=dict(mpc.filter_counts), filter_events=mpc.filter_events)
                    if seed == 0 and not mpc.filter_events:
                        assert all(row[k] == baseline[index][k] for k in full.OUTCOME_KEYS)
                    return row
                row, _ = store.execute(f'task-{index}', evaluate)
                rows.append(row)
                print(index, row['failure'] or 'success', row['steps'], row['filter_counts'], flush=True)
            for index, row in zip(indices, rows, strict=True):
                if verify_unit(output / 'units' / f'task-{index}')[0] != row:
                    raise ValueError('结果与完成单元不一致')
            report = summarize(baseline, rows, indices)
            atomic_write_json(output / 'report.json', dict(status='completed', hashes=hashes,
                seed=seed, episodes=rows, **report, elapsed_seconds=time.perf_counter() - begin,
                cumulative_seconds=budget.elapsed(), promoted=False))
            print(report['comparison'], flush=True)
        except BaseException as exc:
            atomic_write_json(output / 'report.json', dict(status='interrupted', error=str(exc), episodes=rows,
                hashes=hashes, elapsed_seconds=time.perf_counter() - begin, cumulative_seconds=budget.elapsed()))
            raise
        finally:
            budget.save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=('smoke', 'screen', 'target', 'full'), default='smoke')
    parser.add_argument('--prefix', type=int, choices=(1, 10), default=1)
    parser.add_argument('--seed', type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.mode, args.prefix, args.seed)
