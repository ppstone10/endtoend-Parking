"""Attach a diagnostic score head to the same native shared-neural forward."""
from unittest.mock import patch

import numpy as np

from experiments import shared_planner_benefit as base
from experiments import shared_selection_calibration as calibration
from experiments.shared_selection_confidence import ConfidenceSource
from experiments.shared_planner_execution import local_goal, student_candidates
from experiments.neural_exploration_common import compare_execution
from interfaces import Trajectory


class RollingScoreSource(ConfidenceSource):
    def __init__(self, *args, score, **kwargs):
        super().__init__(*args, trigger=.65, gap=.35, **kwargs)
        self.score = score
        self.context = None
        self.score_calls = []

    def _predict(self, model, name, bev, state):
        if self.paths is None:
            with base.old.timed(self.samples, 'network/shared'):
                paths, _, _, cache = student_candidates(self.shared, bev, local_goal(state,self._goal), state, with_cache=True)
                self.context = cache['student_context']
                self.paths = {n:Trajectory(self._to_global(p.points,state),p.dt) for n,p in zip(self.names,paths,strict=True)}
        return self.paths[name]

    def _scores(self, features):
        names = {1:['position'], 4:list(base.NAMES), 2:['position','previous']}[len(features)]
        scores = self.score.risks(self.context, names, features)
        self.score_calls.append(dict(names=names, risks=scores.tolist()))
        return scores

    def next_trajectory(self, state):
        self.score_calls = []
        trajectory, elapsed = super().next_trajectory(state)
        self.decisions[-1].update(context_sha256=base.trajectory_digest(self.context), score_calls=self.score_calls)
        return trajectory, elapsed


def execute(entry, models, vehicle, budget, score):
    def factory(*args, **kwargs):
        return RollingScoreSource(*args, score=score, **kwargs)
    with patch.object(base, 'RecordedPortfolio', factory):
        row = base.execute_episode(entry, 'B', 0, models, vehicle, budget, 600)
    row['timing_valid'] = False
    return row


def audit(entry, row, models, vehicle, budget, score):
    calibration.check_static_trace(entry,row,vehicle)
    replay = execute(entry,models,vehicle,budget,score)
    compare_execution(row,replay,('decisions','success','collision','steps'))


def compare_identity(row, original):
    np.testing.assert_array_equal(row['states'],original['states'])
    np.testing.assert_array_equal(row['commands'],original['commands'])
    for key in ('success','collision','steps'):
        assert row[key] == original[key]
    fields = ('step','selected','global_sha256')
    assert [{k:d[k] for k in fields} for d in row['decisions']] == [{k:d[k] for k in fields} for d in original['decisions']]


def closed_loop_metrics(rows):
    originals = {r['parent_id']:r for r in rows if r['arm']=='old'}
    candidates = {r['parent_id']:r for r in rows if r['arm']=='new'}
    assert originals.keys() == candidates.keys()
    gains = [p for p in originals if not originals[p]['success'] and candidates[p]['success']]
    losses = [p for p in originals if originals[p]['success'] and not candidates[p]['success']]
    introduced = [p for p in originals if not originals[p]['collision'] and candidates[p]['collision']]
    scenes = {}
    for scene in sorted({r['scene'] for r in rows}):
        subset = [r for r in rows if r['scene']==scene]
        scenes[scene] = {arm:dict(success=sum(r['success'] for r in subset if r['arm']==arm),
            collision=sum(r['collision'] for r in subset if r['arm']==arm)) for arm in ('old','new')}
    passed = bool(len(gains)>len(losses) and not introduced and all(
        v['new']['success']>=v['old']['success'] and v['new']['collision']<=v['old']['collision'] for v in scenes.values()))
    return dict(parents=len(originals),gains=gains,losses=losses,introduced_collisions=introduced,scenes=scenes,passed=passed)
