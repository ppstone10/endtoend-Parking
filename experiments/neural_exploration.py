"""统一累计预算下的动态事件、训练侧校准和闭环多阶段探索。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import neural_dynamic_pilot as dynamic
from experiments import shared_selection_calibration as calibration
from experiments.neural_ab_scheduler import PYTHON, scheduler_lock, stop_owned
from experiments.neural_ab_workers import SOURCE, write
from experiments.shared_planner_bank import read_training_tasks
from training.shared_planner_data import parent_partition


def charged_seconds(events, now):
    return sum((event['end'] if event['end'] is not None else now) - event['start'] for event in events)


def initialize(root, carry_activity=None):
    root.mkdir(parents=True, exist_ok=False)
    source = base.read(SOURCE / 'plan.json')
    report = base.read(SOURCE / 'report.json')
    review = base.read(SOURCE / 'independent-review.json')
    assert review['status'] == 'verified' and review['report_sha256'] == base.digest(SOURCE / 'report.json')
    entries = {(t['scope'], t['index']): t for t in source['tasks']}
    a_work = []
    for scene in ('S1_', 'S4_', 'S6_', 'S8_'):
        row = next(r for r in report['episodes'] if r['arm'] == 'A' and r['scope'] == 'development'
            and r['seed'] == 0 and r['scene'].startswith(scene) and r['success']
            and entries[(r['scope'], r['index'])]['metadata'].get('dynamic_event'))
        entry = entries[(row['scope'], row['index'])]
        for variant in ('off', 'metadata', 'early'):
            a_work.append(dict(key=f"a-{entry['index']}-{variant}", entry=entry, variant=variant))
    metadata, starts, manifest = read_training_tasks()
    forbidden = {r['parent_id'] for r in report['episodes']}
    b_parents, independent = [], []
    for scene in ('S4_', 'S8_'):
        for partition in ('fit', 'holdout'):
            candidates = sorted((i for i, m in enumerate(metadata) if m['scene_name'].startswith(scene)
                and 'recovery' not in m and m['task_id'] not in forbidden and parent_partition(m['task_id']) == partition),
                key=lambda i: base.hashlib.sha256(('rolling-calibration-v1|' + metadata[i]['task_id']).encode()).hexdigest())
            count = 2 if partition == 'fit' else 4
            assert len(candidates) >= count
            for rank, index in enumerate(candidates[:count]):
                entry = dict(scope='training', index=index, root_seed=int(manifest['seed']),
                    metadata=metadata[index], start=starts[index].tolist(), partition=partition)
                (b_parents if rank < 2 else independent).append(entry)
    assert len(b_parents) == 8 and len(independent) == 4
    assert len({e['metadata']['task_id'] for e in b_parents + independent}) == 12
    assert all(e['metadata']['task_id'] not in forbidden for e in b_parents + independent)
    files = [Path(name) for name in source['hashes'] if Path(name).suffix in ('.py', '.pt', '.npz')]
    for name, sha in source['hashes'].items():
        if Path(name).suffix in ('.pt', '.npz'): assert base.digest(name) == sha
    files.extend([Path(__file__), Path('experiments/neural_exploration_common.py'),
        Path('experiments/neural_dynamic_pilot.py'), Path('experiments/shared_selection_calibration.py'),
        Path('runtime/dynamic_event.py'), Path('runtime/parking_episode.py'),
        Path('spec/neural_dynamic_calibration.md'), Path('scripts/run_neural_exploration.ps1'),
        Path(base.old.short.MODELS['position']) if 'position' in base.old.short.MODELS else Path(source['protocol']['checkpoint']),
        Path('experiments/candidate_portfolio_study.py'), SOURCE / 'plan.json', SOURCE / 'report.json',
        SOURCE / 'independent-review.json'])
    from experiments.candidate_portfolio_study import TRAIN
    files.append(Path(TRAIN))
    if carry_activity is not None: files.append(carry_activity)
    hashes = {str(p.resolve()): base.digest(p) for p in files}
    for name in hashes:
        path = Path(name)
        if path.suffix in ('.py', '.md', '.ps1'):
            target = root / 'source-snapshot' / path.relative_to(Path.cwd())
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    plan = dict(schema='neural-dynamic-calibration-v1', protocol=source['protocol'], vehicle=source['vehicle'],
        A_work=a_work, B_parents=b_parents, B_independent=independent, hashes=hashes,
        seconds=2400, preflight_seconds=180, S9_read=False, default_changed=False,
        forbidden_parent_count=len(forbidden), fit_parent_count=4, holdout_parent_count=4,
        independent_parent_count=4, online_search=False,
        carried_activity_seconds=base.read(carry_activity)['used_seconds'] if carry_activity else 0.,
        carried_activity_source=str(carry_activity.resolve()) if carry_activity else None)
    write(root / 'plan.json', plan)
    return plan


def launch(root, stages, events, limit):
    children, streams, current = [], [], []
    try:
        for stage in stages:
            stream = (root / f'{stage}.log').open('x', encoding='utf-8')
            streams.append(stream)
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1')
            process = subprocess.Popen([str(PYTHON), '-u', '-X', 'utf8', '-m', 'experiments.neural_exploration',
                stage, '--output', str(root.resolve())], cwd=Path.cwd(), env=env, stdout=stream,
                stderr=subprocess.STDOUT, shell=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            children.append(process)
            event = dict(stage=stage, pid=process.pid, start=time.perf_counter(), end=None, exit_code=None)
            events.append(event)
            current.append(event)
        while True:
            now = time.perf_counter()
            if (root / 'STOP').exists(): raise RuntimeError('探索STOP')
            if charged_seconds(events, now) >= limit: raise TimeoutError('统一累计活动预算耗尽')
            for process, event in zip(children, current, strict=True):
                code = process.poll()
                if code is not None and event['end'] is None:
                    event.update(end=now, exit_code=code)
                    if code != 0: raise RuntimeError(f"{event['stage']}退出{code}，查看独立日志")
            write(root / 'activity.json', dict(used_seconds=charged_seconds(events, now), limit_seconds=limit, events=events))
            if all(e['end'] is not None for e in current): return
            time.sleep(.25)
    finally:
        stop_owned(children)
        for process, event in zip(children, current, strict=True):
            if event['end'] is None: event.update(end=time.perf_counter(), exit_code=process.poll())
        write(root / 'activity.json', dict(used_seconds=charged_seconds(events, time.perf_counter()), limit_seconds=limit, events=events))
        for stream in streams: stream.close()


def finish_report(root, events):
    a = base.read(root / 'A/report.json')
    b = base.read(root / 'B/bank.json')
    fit_report = base.read(root / 'fit/report.json')
    result = dict(status='completed_bounded_exploration', activity_seconds=charged_seconds(events, time.perf_counter()),
        A=a, B=dict(parents=len(b['parents']), frames=len(b['groups']), units=b['count']),
        fit=fit_report, S9_read=False, accepted_model=False,
        plan_sha256=base.digest(root / 'plan.json'))
    for name in ('fit-hidden/report.json', 'closure/report.json', 'independent/report.json'):
        if (root / name).exists(): result[name] = base.read(root / name)
    write(root / 'report.json', result)
    print(dict(status=result['status'], activity_seconds=result['activity_seconds'], B=result['B'], fit=fit_report['status']), flush=True)


def run(root, carry_activity=None):
    with scheduler_lock():
        plan = initialize(root, carry_activity)
        events = [dict(stage='carried-failed-attempts', start=0., end=plan['carried_activity_seconds'], exit_code=1,
                       source=plan['carried_activity_source'])] if plan['carried_activity_seconds'] else []
        try:
            launch(root, ('A-preflight', 'B-preflight'), events, plan['preflight_seconds'])
            for track in ('A', 'B'):
                assert base.read(root / track / 'independent-review-preflight.json')['status'] == 'verified'
            launch(root, ('A', 'B'), events, plan['seconds'])
            launch(root, ('fit',), events, plan['seconds'])
            fit_report = base.read(root / 'fit/report.json')
            directory = 'fit'
            if fit_report['status'] != 'screening_passed' and fit_report.get('trained'):
                launch(root, ('fit-hidden',), events, plan['seconds'])
                directory = 'fit-hidden'
                fit_report = base.read(root / directory / 'report.json')
            if fit_report['status'] == 'screening_passed':
                write(root / 'selected-calibration.json', dict(directory=directory,
                    candidate_sha256=base.digest(root / directory / 'candidate.pt'),
                    bank_sha256=base.digest(root / 'B/bank.json')))
                launch(root, ('closure',), events, plan['seconds'])
                if base.read(root / 'closure/report.json')['status'] == 'pilot_passed':
                    launch(root, ('independent',), events, plan['seconds'])
            finish_report(root, events)
        except BaseException as exc:
            write(root / 'error.json', dict(type=type(exc).__name__, message=str(exc),
                activity_seconds=charged_seconds(events, time.perf_counter())))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'A-preflight', 'B-preflight', 'A', 'B', 'fit', 'fit-hidden', 'closure', 'independent'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--carry-activity-from', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == 'run': run(args.output, args.carry_activity_from)
    elif args.stage.startswith('A'): dynamic.run(args.output, preflight=args.stage.endswith('preflight'))
    elif args.stage.startswith('B'): calibration.collect(args.output, preflight=args.stage.endswith('preflight'))
    elif args.stage in ('fit', 'fit-hidden'): calibration.fit(args.output, full_hidden=args.stage == 'fit-hidden')
    else: calibration.closure(args.output, independent=args.stage == 'independent')
