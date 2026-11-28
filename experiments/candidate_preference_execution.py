"""Continuously apply a neural benefit/harm test to the original B proposal."""
import time
from unittest.mock import patch

import torch

from experiments import shared_planner_benefit as base
from experiments.shared_selection_cache import CachedTrainingSource
from experiments.shared_selection_calibration import check_static_trace
from experiments.neural_exploration_common import compare_execution
from training.candidate_sequence_inputs import candidate_sequence


class PreferenceSource(CachedTrainingSource):
    def __init__(self,*args,score,**kwargs):
        super().__init__(*args,**kwargs)
        self.score = score

    def next_trajectory(self,state):
        started = time.perf_counter_ns()
        original,_ = super().next_trajectory(state)
        frame = self.frames[-1]
        captured = self.input_cache[frame['step']]
        with base.old.timed(self.samples,'candidate_preference'):
            sequence = torch.stack([candidate_sequence(frame['candidates'][name]['points'],frame['candidates'][name]['dt'],
                captured['state'],captured['global_goal'],captured['bev'],captured['extent'],
                self.vehicle.length,self.vehicle.width) for name in frame['names']])
            name = self.score.choose(dict(frame=frame,context=captured['student_context'],sequence=sequence))
        chosen = original
        if name!=frame['selected']:
            self.counts[frame['selected']]-=1
            if self.counts[frame['selected']]==0:del self.counts[frame['selected']]
            self.counts[name]+=1
            chosen = self.mpc._progress_traj if name=='previous' else self.paths[name]
        assert base.trajectory_digest(chosen.points)==frame['candidates'][name]['sha256']
        self.used_previous = name=='previous'
        self.decisions[-1].update(selected=name,original_selected=frame['selected'],
            global_sha256=base.trajectory_digest(chosen.points),context_sha256=base.trajectory_digest(captured['student_context']),
            sequence_sha256=base.trajectory_digest(sequence.numpy()))
        elapsed = (time.perf_counter_ns()-started)/1e6
        self.call_ms[-1]=elapsed
        return chosen,elapsed


def execute(entry,models,vehicle,budget,score):
    def factory(*args,**kwargs):return PreferenceSource(*args,score=score,**kwargs)
    with patch.object(base,'RecordedPortfolio',factory):
        row = base.execute_episode(entry,'B',0,models,vehicle,budget,600)
    row['timing_valid']=False
    return row


def audit(entry,row,models,vehicle,budget,score):
    check_static_trace(entry,row,vehicle)
    replay = execute(entry,models,vehicle,budget,score)
    compare_execution(row,replay,('decisions','success','collision','steps'))
