import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from training import rolling_score_fit as fit
from experiments import rolling_score_study as study
from experiments.rolling_score_execution import RollingScoreSource, closed_loop_metrics
from experiments.rolling_score_diagnosis import parent_folds
from training.rolling_pair_score_fit import ranking_pairs, train_pair_score


class RollingScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def group(self, parent='S4-case', count=4, partition='fit'):
        features = np.zeros((count,13),np.float32)
        features[:,9] = .5
        return dict(parent_id=parent,partition=partition,context=np.arange(128,dtype=np.float32)/128,
            frame=dict(names=list(fit.HEADS[:count]),features=features.tolist(),selected='position'),
            outcomes=[dict(head=n,success=i>0,collision=i==0,hit_next_cycle=False)
                      for i,n in enumerate(fit.HEADS[:count])])

    def test_zero_extension_preserves_original_risk_for_all_heads(self):
        torch.manual_seed(3)
        old = nn.Sequential(nn.Linear(13,24),nn.Tanh(),nn.Linear(24,1)).eval()
        center,scale = torch.arange(13,dtype=torch.float32)/10,torch.ones(13)*2
        group = self.group(count=5)
        features = np.asarray(group['frame']['features'],np.float32)
        expected = old((torch.from_numpy(features)-center)/scale).sigmoid().detach().numpy().ravel()
        for arm in fit.ARMS:
            score = fit.initialize_score(arm,[group],(old,center,scale))
            actual = score.risks(group['context'],group['frame']['names'],features)
            np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)

    def test_parent_and_query_weight_does_not_follow_candidate_count(self):
        groups = [self.group('S4-a',4),self.group('S4-a',5),self.group('S8-b',4)]
        weights = fit.candidate_weights(groups)
        self.assertAlmostEqual(float(weights[:4].sum()),.25)
        self.assertAlmostEqual(float(weights[4:9].sum()),.25)
        self.assertAlmostEqual(float(weights[9:].sum()),.5)

    def test_rejects_holdout_training_and_invalid_head_inputs(self):
        with self.assertRaisesRegex(ValueError,'fit parents'):
            fit.train_score('context_full',[self.group(partition='holdout')],None,None)
        for names in (['position','position'],['expert']):
            with self.assertRaises(ValueError):
                fit.score_inputs(np.zeros(128),names,np.zeros((len(names),13)),True)
        with self.assertRaises(ValueError):
            fit.score_inputs(np.full(128,np.nan),['position'],np.zeros((1,13)),True)

    def test_joint_risk_retains_either_target_hazard(self):
        group = self.group()
        for arm,expected in [('context_near',.9),('context_full',.1),('context_joint',.9)]:
            score = fit.RollingScore(arm,torch.zeros(146),torch.ones(146))
            with torch.no_grad():
                for p in score.parameters(): p.zero_()
                score.net[2].bias.copy_(torch.logit(torch.tensor([.9,.1])))
            actual = score.risks(group['context'],group['frame']['names'],group['frame']['features'])
            np.testing.assert_allclose(actual,expected,atol=1e-6)

    def test_runtime_previous_reference_keeps_its_identity(self):
        source = object.__new__(RollingScoreSource)
        source.context,source.score_calls = np.zeros(128),[]
        class NamedScore:
            def risks(self,context,names,features):
                return np.array([fit.HEADS.index(name)/5 for name in names])
        source.score = NamedScore()
        np.testing.assert_array_equal(source._scores(np.zeros((2,13))),[0,.8])
        self.assertEqual(source.score_calls[-1]['names'],['position','previous'])
        np.testing.assert_array_equal(source._scores(np.zeros((4,13))),[0,.2,.4,.6])

    def test_any_new_collision_blocks_net_success_gain(self):
        rows = []
        for i,old_success,new_success in [(0,False,True),(1,False,True),(2,True,False)]:
            for arm,success in [('old',old_success),('new',new_success)]:
                rows.append(dict(parent_id=str(i),scene='S4',arm=arm,success=success,collision=not success))
        metrics = closed_loop_metrics(rows)
        self.assertEqual(len(metrics['gains']),2)
        self.assertEqual(len(metrics['introduced_collisions']),1)
        self.assertFalse(metrics['passed'])

    def test_cross_validation_splits_by_parent_and_scene(self):
        groups = [self.group(f'{scene}-{i}') for scene in ('S4','S8') for i in range(16)]
        assignment = parent_folds(groups)
        for fold in range(4):
            parents = [p for p,f in assignment.items() if f==fold]
            self.assertEqual(len(parents),8)
            self.assertEqual(sum(p.startswith('S4-') for p in parents),4)
        self.assertEqual(assignment,parent_folds(list(reversed(groups))))
        with self.assertRaises(ValueError):
            parent_folds([self.group(partition='holdout')])

    def test_ranking_pairs_compare_outcomes_only_within_each_query(self):
        groups = [self.group('S4-a',4),self.group('S8-b',5)]
        good,bad,weights = ranking_pairs(groups)
        self.assertEqual(len(good),7)
        self.assertTrue(bool(((good[:3]<4)&(bad[:3]<4)).all()))
        self.assertTrue(bool(((good[3:]>=4)&(bad[3:]>=4)).all()))
        self.assertAlmostEqual(float(weights[:3].sum()),.5)
        self.assertAlmostEqual(float(weights[3:].sum()),.5)
        with self.assertRaises(ValueError):
            train_pair_score([self.group(partition='holdout')],None,None)

    def test_holdout_winner_cannot_replace_fit_selected_candidate(self):
        good = dict(arrived=5,collision=0,introduced=0,introduced_parent_ids=[],recovered_parent_ids=['a'],scenes={})
        better = dict(good,arrived=6)
        original = dict(good,arrived=4,recovered_parent_ids=[])
        bad = dict(original,arrived=3,collision=1)
        groups = [self.group(),self.group('S4-held',partition='holdout')]
        def metrics(score,subset):
            if score is None:return original
            if subset[0]['partition']=='fit':return better if score=='context_full' else good
            self.assertTrue((directory/'selection.json').exists())
            return bad if score=='context_full' else good
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with patch.object(fit,'train_score',side_effect=lambda a,*args:(a,{})), \
                 patch.object(fit,'save_score',side_effect=lambda p,*args:p.write_bytes(b'checkpoint')), \
                 patch.object(fit,'load_score',side_effect=lambda p:p.stem), \
                 patch.object(fit,'selection_metrics',side_effect=metrics):
                candidate,passed = study.fit_and_screen(directory,directory,groups,None,None)
            self.assertEqual(candidate,'context_full')
            self.assertFalse(passed)
            self.assertEqual(json.loads((directory/'selection.json').read_text())['chosen'],'context_full')


if __name__=='__main__':
    unittest.main()
