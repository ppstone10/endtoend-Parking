"""同一累计2400秒内继续A响应周期与B风险标签时域对照。"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch

from experiments import shared_planner_benefit as base
from experiments import neural_response_cadence as response
from experiments import shared_risk_horizon as horizon
from experiments.neural_ab_scheduler import PYTHON, scheduler_lock, stop_owned
from experiments.neural_ab_workers import write
from experiments.neural_exploration import charged_seconds


def run(source, output):
    with scheduler_lock():
        source_report = base.read(source / 'report.json')
        activity = base.read(source / 'activity.json')
        assert source_report['status'] == 'completed_bounded_exploration'
        assert all(e['end'] is not None for e in activity['events'])
        carried = activity['used_seconds']
        if carried >= 2400: raise TimeoutError('原探索累计预算已用尽')
        output.mkdir(parents=True, exist_ok=False)
        files = [Path(__file__), Path('experiments/neural_response_cadence.py'), Path('experiments/shared_risk_horizon.py'),
            Path('spec/neural_response_cadence.md'), Path('spec/neural_risk_horizons.md'),
            source / 'plan.json', source / 'report.json', source / 'activity.json']
        hashes = {str(p.resolve()): base.digest(p) for p in files}
        for path in files:
            if path.suffix in ('.py', '.md'):
                snapshot = output / 'source-snapshot' / path.resolve().relative_to(Path.cwd())
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, snapshot)
        independent = source_report.get('independent/report.json')
        stages = ('A',) if independent and independent['status'] == 'pilot_passed' else ('A', 'B')
        write(output / 'plan.json', dict(schema='neural-exploration-extensions-v1', source=str(source.resolve()),
            carried_activity_seconds=carried, total_limit_seconds=2400, stages=stages, hashes=hashes,
            source_independent_success=bool(independent and independent['status'] == 'pilot_passed'), S9_read=False))
        events = [dict(stage='carried-source-exploration', start=0., end=carried, exit_code=0)]
        children, streams = [], []
        try:
            for stage in stages:
                stream = (output / f'{stage}.log').open('x', encoding='utf-8')
                streams.append(stream)
                process = subprocess.Popen([str(PYTHON), '-u', '-X', 'utf8', '-m', 'experiments.neural_exploration_extensions',
                    stage, '--source', str(source.resolve()), '--output', str(output.resolve())],
                    cwd=Path.cwd(), env=dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                        OPENBLAS_NUM_THREADS='1', PYTHONUTF8='1'), stdout=stream, stderr=subprocess.STDOUT,
                    shell=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                children.append(process)
                events.append(dict(stage=stage, pid=process.pid, start=time.perf_counter(), end=None, exit_code=None))
            while True:
                now = time.perf_counter()
                if (output / 'STOP').exists(): raise RuntimeError('扩展STOP')
                if charged_seconds(events, now) >= 2400: raise TimeoutError('同任务累计活动2400秒已到')
                for process, event in zip(children, events[1:], strict=True):
                    code = process.poll()
                    if code is not None and event['end'] is None:
                        event.update(end=now, exit_code=code)
                        if code != 0: raise RuntimeError(f"扩展{event['stage']}退出{code}")
                write(output / 'activity.json', dict(used_seconds=charged_seconds(events, now), limit_seconds=2400, events=events))
                if all(e['end'] is not None for e in events): break
                time.sleep(.25)
            for name, sha in hashes.items(): assert base.digest(name) == sha, name
            write(output / 'report.json', dict(status='completed', source=str(source.resolve()),
                total_activity_seconds=charged_seconds(events, time.perf_counter()),
                A=base.read(output / 'A/report.json'), B=base.read(output / 'B/report.json') if 'B' in stages else None,
                S9_read=False, accepted_model=False, plan_sha256=base.digest(output / 'plan.json')))
        except BaseException as exc:
            write(output / 'error.json', dict(type=type(exc).__name__, message=str(exc)))
            raise
        finally:
            stop_owned(children)
            for process, event in zip(children, events[1:], strict=True):
                if event['end'] is None: event.update(end=time.perf_counter(), exit_code=process.poll())
            write(output / 'activity.json', dict(used_seconds=charged_seconds(events, time.perf_counter()), limit_seconds=2400, events=events))
            for stream in streams: stream.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('run', 'A', 'B'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.stage == 'run': run(args.source, args.output)
    elif args.stage == 'A': response.run(args.source, args.output / 'A', scheduler_owned=True)
    else: horizon.run(args.source, args.output / 'B')
