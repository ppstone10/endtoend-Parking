from collections import Counter
from copy import deepcopy
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from experiments import neural_ab_scheduler as scheduler
from experiments import neural_ab_workers as workers
from interfaces import GoalPose, Trajectory, VehicleState


class SchedulerTests(unittest.TestCase):
    def test_baseline_has_no_intervention_collision_window(self):
        golden = dict(states=np.array([[0., 0., 0., 0., 0.], [.1, 0., 0., 1., 0.]]),
            commands=np.array([[1., 0.]]), decisions=[], steps=1, collision=True)
        def execute(*args):
            workers.base.RecordedPortfolio()
            return deepcopy(golden)
        item = dict(track='B', forced_head=None, intervention_step=-1, key='baseline', entry={}, seed=0)
        with patch.object(workers, 'LaterHeadSource', return_value=SimpleNamespace(intervention=None)), \
             patch.object(workers.base, 'execute_episode', execute), \
             patch.object(workers, 'existing_row', return_value=golden):
            row = workers.execute_item(item, None, None, None)
        self.assertIsNone(row['hit_next_cycle'])

    def test_global_lock_rejects_second_owner_and_releases(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'lock'
            with scheduler.scheduler_lock(path):
                with self.assertRaises(FileExistsError):
                    with scheduler.scheduler_lock(path): pass
            self.assertFalse(path.exists())

    def test_timeout_reaps_both_owned_processes(self):
        children = []
        class Child:
            def __init__(self, *args, **kwargs):
                self.pid = len(children) + 1
                self.code = None
                children.append(self)
            def poll(self): return self.code
            def terminate(self): self.code = -15
            def wait(self, timeout): return self.code
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(scheduler.subprocess, 'Popen', Child):
                with self.assertRaises(TimeoutError):
                    scheduler.run_jobs(Path(directory), ('A', 'B'), time.perf_counter(), time.perf_counter() - 1)
            self.assertEqual(len(children), 2)
            self.assertTrue(all(c.code == -15 for c in children))

    def test_functional_technical_failure_blocks_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(scheduler, 'scheduler_lock', return_value=nullcontext()), \
                 patch.object(scheduler, 'initialize', return_value={'seconds': 20}), \
                 patch.object(scheduler, 'run_jobs', side_effect=RuntimeError('worker error')) as jobs:
                with self.assertRaises(RuntimeError): scheduler.run(root)
            self.assertEqual(jobs.call_count, 1)
            self.assertEqual(jobs.call_args.args[1], ('A', 'B'))
            self.assertTrue((root / 'error.json').exists())

    def test_later_query_replaces_one_native_head_then_resumes(self):
        source = object.__new__(workers.LaterHeadSource)
        source.intervention_step = 20
        source.forced_head = 'reflection'
        source.intervention = None
        source.bev_sha256 = 'same-bev'
        source._goal = GoalPose(1, 0, 0)
        source.mpc = SimpleNamespace(search_counts={'solves': 10})
        source.counts = Counter()
        source.decisions = []
        position = Trajectory(np.array([[0., 0., 0.], [1., 0., 0.]]), .2)
        reflection = Trajectory(np.array([[0., 0., 0.], [1., .1, 0.]]), .2)
        def original(current, state):
            current.paths = dict(position=position, reflection=reflection)
            current.counts['position'] += 1
            current.decisions.append(dict(step=current.mpc.search_counts['solves'], selected='position',
                global_sha256=workers.base.trajectory_digest(position.points)))
            return position, 1.
        with patch.object(workers.base.RecordedPortfolio, 'next_trajectory', original):
            self.assertIs(source.next_trajectory(VehicleState(0, 0, 0))[0], position)
            self.assertIsNone(source.intervention)
            source.mpc.search_counts['solves'] = 20
            self.assertIs(source.next_trajectory(VehicleState(0, 0, 0))[0], reflection)
            self.assertEqual(source.intervention['step'], 20)
            self.assertEqual(source.intervention['candidates']['reflection']['points'], reflection.points.tolist())
            source.mpc.search_counts['solves'] = 30
            self.assertIs(source.next_trajectory(VehicleState(0, 0, 0))[0], position)
        self.assertEqual(source.counts, Counter(position=2, reflection=1))


if __name__ == '__main__': unittest.main()
