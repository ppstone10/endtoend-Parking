"""Use one current shared forward and score its unmodified candidates against that BEV."""
from unittest.mock import patch

import torch

from experiments import shared_planner_benefit as base
from experiments.shared_selection_confidence import ConfidenceSource
from experiments.shared_planner_execution import local_goal,student_candidates
from experiments.neural_exploration_common import compare_execution
from experiments.shared_selection_calibration import check_static_trace
from interfaces import Trajectory
from training.candidate_sequence_inputs import candidate_sequence


class CandidateSequenceSource(ConfidenceSource):
    def __init__(self,*args,score,**kwargs):
        super().__init__(*args,trigger=.65,gap=.35,**kwargs)
        self.score = score
        self.sequence_cache = {}

    def _predict(self,model,name,bev,state):
        if self.paths is None:
            with base.old.timed(self.samples,'network/shared'):
                paths,_,_,cache = student_candidates(self.shared,bev,local_goal(state,self._goal),state,with_cache=True)
                self.paths = {n:Trajectory(self._to_global(p.points,state),p.dt) for n,p in zip(self.names,paths,strict=True)}
                self.context,self.current_bev,self.current_state = cache['student_context'],bev,state.to_array().copy()
        return self.paths[name]

    def _scores(self,features):
        names = {1:['position'],4:list(base.NAMES),2:['position','previous']}[len(features)]
        with base.old.timed(self.samples,'candidate_score'):
            for name in names:
                if name not in self.sequence_cache:
                    path = self.mpc._progress_traj if name=='previous' else self.paths[name]
                    self.sequence_cache[name] = candidate_sequence(path.points,path.dt,self.current_state,
                        [self._goal.x,self._goal.y,self._goal.yaw],self.current_bev.data,self.current_bev.extent,
                        self.vehicle.length,self.vehicle.width)
            sequence = torch.stack([self.sequence_cache[n] for n in names])
            risks = self.score.risks(self.context,names,features,sequence)
        self.score_calls.append(dict(names=names,risks=risks.tolist(),sequence_sha256=base.trajectory_digest(sequence.numpy())))
        return risks

    def next_trajectory(self,state):
        self.sequence_cache,self.score_calls = {},[]
        trajectory,elapsed = super().next_trajectory(state)
        self.decisions[-1].update(context_sha256=base.trajectory_digest(self.context),
            bev_sha256=base.trajectory_digest(self.current_bev.data),score_calls=self.score_calls)
        return trajectory,elapsed


def execute(entry,models,vehicle,budget,score):
    def factory(*args,**kwargs):return CandidateSequenceSource(*args,score=score,**kwargs)
    with patch.object(base,'RecordedPortfolio',factory):
        row = base.execute_episode(entry,'B',0,models,vehicle,budget,600)
    row['timing_valid'] = False
    return row


def audit(entry,row,models,vehicle,budget,score):
    check_static_trace(entry,row,vehicle)
    replay = execute(entry,models,vehicle,budget,score)
    compare_execution(row,replay,('decisions','success','collision','steps'))
