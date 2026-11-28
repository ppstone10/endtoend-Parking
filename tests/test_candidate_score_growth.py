from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
from unittest.mock import patch

from experiments import candidate_score_growth as growth
from experiments.candidate_score_growth_learning import stratified_folds
from experiments import candidate_score_growth_learning as learning
from interfaces import VehicleState
from sim.tasks import TaskGoal
from sim.obstacles import RectangleObstacle


class CandidateGrowthTests(unittest.TestCase):
    def test_new_id_or_noise_seed_is_not_new_physical_task(self):
        goal=TaskGoal('w0',5.5,0.,0.,.2,.17,'weigh_pad')
        env=SimpleNamespace(world_size=55.,obstacles=[RectangleObstacle(-25,25,2,2.5)])
        task=SimpleNamespace(scene=SimpleNamespace(env=env),start=VehicleState(-10,0,0),task_id='a',seed=1)
        physical,geometry=growth.physical_fingerprints(task,goal)
        task.task_id,task.seed='renamed',999
        self.assertEqual(growth.physical_fingerprints(task,goal),(physical,geometry))
        task.start=VehicleState(-9,0,0)
        changed,new_geometry=growth.physical_fingerprints(task,goal)
        self.assertNotEqual(changed,physical)
        self.assertEqual(new_geometry,geometry)

    def test_96_parent_folds_are_disjoint_and_scene_balanced(self):
        groups=[dict(parent_id=f'{scene}-{i}',partition='fit') for scene in ('S4','S8') for i in range(48)]
        assignment=stratified_folds(groups+groups)
        for fold in range(4):
            held={p for p,f in assignment.items() if f==fold}
            self.assertEqual(len(held),24)
            self.assertEqual(sum(p.startswith('S4-') for p in held),12)
            self.assertEqual(len(set(assignment)-held),72)
        self.assertEqual(assignment,stratified_folds(list(reversed(groups))))
        with self.assertRaises(ValueError):stratified_folds([dict(parent_id='S4-x',partition='holdout')])

    def test_child_collection_observes_outer_stop_and_restores_patch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            output=root/'preparation'
            output.mkdir()
            child=root/'child'
            child.mkdir()
            budget=growth.GrowthBudget(root,output,2400,100.)
            (root/'STOP').touch()
            original=growth.common.Budget.check
            def fake_collect(*args):growth.common.Budget(child,child).check()
            with patch.object(growth.expanded,'collect',side_effect=fake_collect):
                with self.assertRaisesRegex(RuntimeError,'pipeline STOP'):
                    growth.collect_with_outer_budget(child,budget,preflight=True)
            self.assertIs(growth.common.Budget.check,original)
            self.assertGreaterEqual(budget.elapsed(),100.)

    def test_three_checkpoints_freeze_before_holdout_and_runner_up_cannot_promote(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            banks=[root/'old',root/'shard-1',root/'shard-2']
            data={}
            entries=[]
            for bank_index,bank in enumerate(banks):
                (bank/'B').mkdir(parents=True)
                groups=[dict(parent_id=f'{s}-bank{bank_index}-{i}',partition=p)
                    for s in ('S4','S8') for p,n in [('fit',16),('holdout',4)] for i in range(n)
                    # partition is part of identity, as real task IDs are globally unique.
                ]
                for g in groups:g['parent_id']+='-'+g['partition']
                data[(str(bank),'fit')]=[g for g in groups if g['partition']=='fit']
                data[(str(bank),'holdout')]=[g for g in groups if g['partition']=='holdout']
                for name in ('plan.json','B/independent-review.json','completion.json'):(bank/name).write_text('{}')
                (bank/'B/bank.json').write_text(json.dumps(dict(parents=[g['parent_id'] for g in groups])))
                if bank_index:entries += [dict(metadata=dict(task_id=g['parent_id'])) for g in groups]
            def read_groups(bank,partition,budget):
                if partition=='holdout':
                    self.assertTrue((root/'learning/selection.json').exists())
                    for size in (32,64,96):self.assertTrue((root/f'learning/size-{size}.pt').exists())
                return data[(str(bank),partition)]
            def metric_values(groups,arrived,collision,gain=False,harm=False):
                count=len(groups)
                result=dict(queries=count,arrived=arrived,collision=collision,recovered=4 if gain else 0,
                    introduced=1 if harm else 0,switches=4 if gain or harm else 0,
                    recovered_parent_ids=[g['parent_id'] for g in groups[:4]] if gain else [],
                    introduced_parent_ids=[groups[0]['parent_id']] if harm else [])
                result['scenes']={s:dict(arrived=arrived//2,collision=collision//2,
                    old_arrived=count//4,old_collision=count//4) for s in ('S4','S8')}
                return result
            def metrics(model,groups):
                if groups[0]['partition']=='fit':return metric_values(groups,20,4,True)
                return metric_values(groups,7,9,False,True) if model=='size-96' else metric_values(groups,12,4,True)
            plan=dict(source=str(banks[0]),hashes={},B_parents=entries,B_independent=[dict(metadata=dict(task_id='untouched'))])
            budget=SimpleNamespace(check=lambda:None)
            with patch.object(learning,'load_partition',side_effect=read_groups), \
                 patch.object(learning.base.old.short,'load_head',return_value=None), \
                 patch.object(learning.preference,'train',side_effect=lambda gs,*_:('size-'+str(len(gs)),{})), \
                 patch.object(learning,'save_preference',side_effect=lambda p,*_:p.write_bytes(b'fixed')), \
                 patch.object(learning.preference,'metrics',side_effect=metrics), \
                 patch.object(learning.inputs.old,'selection_metrics',side_effect=lambda _,gs:metric_values(gs,len(gs)//2,len(gs)//2)):
                report=learning.run_learning(root,plan,budget)
            held=json.loads((root/'learning/holdout-review.json').read_text())
            self.assertTrue(report['cv_passed'])
            self.assertFalse(report['blind_passed'])
            self.assertEqual(held['selected_size'],96)
            self.assertIsNone(report['closure'])
            self.assertFalse((root/'closure').exists())


if __name__=='__main__':unittest.main()
