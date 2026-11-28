"""A/B功能双进程并行，全部退出后再执行唯一独占计时进程。"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from experiments import shared_planner_benefit as base
from experiments.exploration_store import verify_unit
from experiments.neural_ab_workers import SOURCE, write


PYTHON = Path('D:/conda/envs/endtoend-parking/python.exe')
GLOBAL_LOCK = Path('runs/verification/.neural-ab-scheduler.lock')


@contextmanager
def scheduler_lock(path=GLOBAL_LOCK):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        if path.exists() and path.read_text(encoding='utf-8') == str(os.getpid()):
            path.unlink()


def stop_owned(processes):
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def run_jobs(root, tracks, started, deadline):
    processes, streams, events = [], [], []
    try:
        for track in tracks:
            stream = (root / f'{track}.log').open('x', encoding='utf-8')
            streams.append(stream)
            env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       NUMEXPR_NUM_THREADS='1', PYTHONUTF8='1')
            command = [str(PYTHON), '-u', '-X', 'utf8', '-m', 'experiments.neural_ab_workers', track,
                       '--root', str(root.resolve())]
            process = subprocess.Popen(command, cwd=Path.cwd(), env=env, stdout=stream,
                stderr=subprocess.STDOUT, shell=False,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            processes.append(process)
            events.append(dict(track=track, pid=process.pid, start_seconds=time.perf_counter() - started,
                               end_seconds=None, exit_code=None))
        while True:
            if (root / 'STOP').exists():
                raise RuntimeError('STOP：停止本次调度子进程')
            if time.perf_counter() >= deadline:
                raise TimeoutError('调度总预算耗尽，不自动续跑')
            for event, process in zip(events, processes, strict=True):
                code = process.poll()
                if code is not None and event['end_seconds'] is None:
                    event.update(end_seconds=time.perf_counter() - started, exit_code=code)
                    if code != 0:
                        raise RuntimeError(f"{event['track']}进程退出{code}，查看独立日志")
            write(root / 'schedule-progress.json', dict(events=events, elapsed_seconds=time.perf_counter() - started))
            if all(e['end_seconds'] is not None for e in events):
                return events
            time.sleep(.25)
    finally:
        stop_owned(processes)
        for event, process in zip(events, processes, strict=True):
            if event['end_seconds'] is None:
                event.update(end_seconds=time.perf_counter() - started, exit_code=process.poll())
        write(root / ('functional-processes.json' if len(tracks) > 1 else 'timing-process.json'), events)
        for stream in streams:
            stream.close()


def initialize(root, preflight):
    if Path(sys.executable).resolve() != PYTHON.resolve():
        raise ValueError('必须使用指定conda Python')
    root.mkdir(parents=True, exist_ok=False)
    source_plan, report, audit = (base.read(SOURCE / name) for name in ('plan.json', 'report.json', 'independent-review.json'))
    if audit['status'] != 'verified' or audit['report_sha256'] != base.digest(SOURCE / 'report.json'):
        raise ValueError('源报告没有有效独立审核')
    entries = {(t['scope'], t['index']): t for t in source_plan['tasks']}
    rows = report['episodes']
    work = {'A': [], 'B': []}
    for scene in ('S1_', 'S4_', 'S6_', 'S8_'):
        for success in ((True,) if scene == 'S1_' else (True, False)):
            row = next(r for r in rows if r['arm'] == 'A' and r['scope'] == 'development'
                       and r['scene'].startswith(scene) and r['success'] == success
                       and (success or r['collision']))
            work['A'].append(dict(track='A', entry=entries[(row['scope'], row['index'])], seed=row['seed'],
                key=f"a-{row['index']}-s{row['seed']}"))
    for index in (180, 181):
        entry = entries[('fresh', index)]
        original, _ = verify_unit(SOURCE / 'units' / base.key_for(entry, 1, 'B'))
        assert original['collision']
        work['B'].append(dict(track='B', entry=entry, seed=1, intervention_step=-1, forced_head=None,
                             key=f'b-{index}-baseline'))
        steps = [q['step'] for q in original['decisions'][-3:]]
        for step in steps:
            for head in base.NAMES:
                work['B'].append(dict(track='B', entry=entry, seed=1, intervention_step=step, forced_head=head,
                                     key=f'b-{index}-q{step}-{head}'))
    paired = {(r['scope'], r['index'], r['seed'], r['arm']): r for r in rows}
    timing_tasks = []
    for scene in ('S1_', 'S2_', 'S4_', 'S8_'):
        row = next(r for r in rows if r['arm'] == 'A' and r['scope'] == 'development' and r['seed'] == 0
                   and r['scene'].startswith(scene) and r['success']
                   and paired[(r['scope'], r['index'], 0, 'B')]['success'])
        timing_tasks.append(entries[(row['scope'], row['index'])])
    if preflight:
        work['A'] = work['A'][:1]
        work['B'] = [work['B'][0], *work['B'][9:13]]
        timing_tasks = timing_tasks[:1]
    hashes = {}
    for name, sha in source_plan['hashes'].items():
        path = Path(name)
        if path.suffix in ('.pt', '.npz') and base.digest(path) != sha:
            raise ValueError(f'源权重/数据改变：{name}')
        if path.suffix in ('.py', '.pt', '.npz'):
            hashes[str(path.resolve())] = base.digest(path)
    own = [Path(__file__), Path('experiments/neural_ab_workers.py'), Path('experiments/neural_ab_worker_audit.py'),
           Path('runtime/parking_episode.py'), Path('runtime/parking_completion.py'),
           Path('spec/neural_ab_scheduling.md'), Path('scripts/run_neural_ab_scheduler.ps1'),
           SOURCE / 'plan.json', SOURCE / 'report.json', SOURCE / 'independent-review.json']
    hashes.update({str(p.resolve()): base.digest(p) for p in own})
    for name in hashes:
        path = Path(name)
        if path.suffix in ('.py', '.md', '.ps1'):
            target = root / 'source-snapshot' / path.relative_to(Path.cwd())
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    plan = dict(schema='neural-ab-scheduler-v1', preflight=preflight,
        seconds=180 if preflight else 1500, protocol=source_plan['protocol'], vehicle=source_plan['vehicle'],
        work=work, timing_tasks=timing_tasks, hashes=hashes, threads_per_worker=1,
        source=str(SOURCE.resolve()), S9_read=False, training_started=False,
        timing_contract='original driving only; loading/warmup/independent audit excluded from planning samples')
    write(root / 'plan.json', plan)
    return plan


def run(root, preflight=False):
    with scheduler_lock():
        plan = initialize(root, preflight)
        started = time.perf_counter()
        deadline = started + plan['seconds']
        try:
            functional = run_jobs(root, ('A', 'B'), started, deadline)
            for track in ('A', 'B'):
                audit = base.read(root / track / 'independent-review.json')
                assert audit['status'] == 'verified' and audit['count'] == len(plan['work'][track])
                assert audit['report_sha256'] == base.digest(root / track / 'report.json')
                assert audit['plan_sha256'] == base.digest(root / 'plan.json')
            assert all(e['exit_code'] == 0 for e in functional)
            timing = run_jobs(root, ('timing',), started, deadline)
            assert min(e['start_seconds'] for e in timing) >= max(e['end_seconds'] for e in functional)
            overlap = min(e['end_seconds'] for e in functional) - max(e['start_seconds'] for e in functional)
            result = dict(status='completed', functional_processes=functional, timing_process=timing,
                functional_overlap_seconds=max(0., overlap), controlled_timing_overlap_seconds=0.,
                elapsed_seconds=time.perf_counter() - started, plan_sha256=base.digest(root / 'plan.json'),
                timing_report_sha256=base.digest(root / 'timing/report.json'),
                reviewed_counts={t: len(plan['work'][t]) for t in ('A', 'B')},
                source_unchanged=True, S9_read=False, B_current_weights_adopted=False)
            for name, sha in plan['hashes'].items():
                assert base.digest(name) == sha, name
            write(root / 'report.json', result)
            print(result, flush=True)
        except BaseException as exc:
            write(root / 'error.json', dict(type=type(exc).__name__, message=str(exc), elapsed_seconds=time.perf_counter() - started))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    run(args.output, args.preflight)
