"""同次共享前向缓存扩展；监督点和控制流程保持原样。"""
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

from experiments import shared_planner_benefit as base
from experiments import shared_selection_calibration as calibration
from experiments import exploration_store as storage
from experiments.neural_exploration_common import compare_execution
from experiments.shared_planner_execution import local_goal, student_candidates
from interfaces import Trajectory, VehicleState


def expanded_query_steps(row):
    steps = [f['step'] for f in row['frames']]
    return sorted({steps[0], steps[len(steps)//2], steps[max(0,len(steps)-3)], steps[-1]})


class CachedTrainingSource(calibration.TrainingSource):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_cache = {}

    def _predict(self, model, name, bev, state):
        self.bev = bev
        if self.paths is None:
            with base.old.timed(self.samples, 'network/shared'):
                target = local_goal(state,self._goal)
                paths, _, _, cache = student_candidates(self.shared,bev,target,state,with_cache=True)
                self.paths = {n:Trajectory(self._to_global(p.points,state),p.dt) for n,p in zip(self.names,paths,strict=True)}
            step = self.mpc.search_counts['solves']
            if self.target_step is None or step == self.target_step:
                self.input_cache[step] = dict(**cache, bev=bev.data.copy(), channels=list(bev.channels),
                    resolution=bev.resolution, extent=list(bev.extent), camera_projection=bev.camera_projection,
                    state=state.to_array().copy(), local_goal=np.array([target.x,target.y,target.yaw]),
                    global_goal=np.array([self._goal.x,self._goal.y,self._goal.yaw]),
                    stop_threshold=self.shared.stop_threshold, dt=self.shared.dt)
        return self.paths[name]


def verify_cache(row):
    frames = {f['step']:f for f in row['frames']}
    for step, cache in row['input_cache'].items():
        frame = frames[step]
        np.testing.assert_array_equal(cache['state'],row['states'][step])
        np.testing.assert_array_equal(cache['global_goal'],frame['goal'])
        assert base.trajectory_digest(cache['bev']) == frame['bev_sha256']
        assert cache['bev'].shape[0] == 5 and cache['camera_projection']=='per_view_v2'
        assert cache['student_context'].shape == (128,)
        for index,name in enumerate(base.NAMES):
            logits = torch.as_tensor(cache['student_stop_logits'][index])
            stop = torch.nonzero(logits.sigmoid()>=cache['stop_threshold'],as_tuple=False)
            length = int(stop[0,0])+1 if stop.numel() else len(logits)
            points = cache['student_points'][index,:length]
            expected = base.NetworkSource._to_global(points,VehicleState.from_array(cache['state']))
            np.testing.assert_array_equal(expected,frame['candidates'][name]['points'])
            assert base.trajectory_digest(expected)==frame['candidates'][name]['sha256']


def collect(root, preflight=False):
    plan=base.read(root/'plan.json')
    original_execute = calibration.execute
    def execute(entry,models,vehicle,budget,*,step=None,head=None):
        observed={}
        def factory(*args,**kwargs):
            source=CachedTrainingSource(*args,**kwargs)
            observed['source']=source
            return source
        with patch.object(calibration,'TrainingSource',factory):
            row=original_execute(entry,models,vehicle,budget,step=step,head=head)
        selected=expanded_query_steps(row) if step is None else [step]
        row['input_cache']={s:observed['source'].input_cache[s] for s in selected}
        verify_cache(row)
        if step is None:
            old_unit=Path(plan['source'])/'B/units'/f"parent-{entry['index']}-baseline"
            if (old_unit/'completed.json').exists():
                golden,_=storage.verify_unit(old_unit)
                assert golden['parent_id']==entry['metadata']['task_id']
                compare_execution(row,golden,('decisions','success','collision','steps'))
        return row
    def audit(entry,row,models,vehicle,budget,step,head):
        calibration.check_static_trace(entry,row,vehicle)
        verify_cache(row)
        replay=execute(entry,models,vehicle,budget,step=step,head=head)
        compare_execution(row,replay,('frames','intervention','decisions','success','collision','steps'))
        assert row['input_cache'].keys()==replay['input_cache'].keys()
        for s,cache in row['input_cache'].items():
            for name,value in cache.items():
                actual=replay['input_cache'][s][name]
                if isinstance(value,np.ndarray):np.testing.assert_array_equal(value,actual)
                else:assert value==actual
    with patch.object(calibration,'execute',execute), patch.object(calibration,'audit_static',audit), \
         patch.object(calibration,'query_steps',expanded_query_steps):
        calibration.collect(root,preflight=preflight)
