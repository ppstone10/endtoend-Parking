import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from experiments import candidate_goal_heading as heading
from training.candidate_preference import CandidatePreference


class GoalHeadingTests(unittest.TestCase):
    def test_heading_checkpoint_roundtrip_and_old_schema_rejection(self):
        model=heading.extend_model(CandidatePreference(torch.zeros(146),torch.ones(146)))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'heading.pt'
            heading.save_model(path,model,[dict(parent_id='fit')])
            restored=heading.reload_model(path)
            for key,value in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key],value,rtol=0,atol=0)
            old=Path(directory)/'old.pt'
            torch.save(dict(schema='candidate-preference-growth-v1'),old)
            with self.assertRaises(ValueError):heading.reload_model(old)

    def test_old_channels_unchanged_and_target_heading_is_explicit(self):
        sequence=torch.randn(2,62,32)
        sequence[:,2]=np.sin(.8)
        sequence[:,3]=np.cos(.8)
        before=sequence.clone()
        augmented=heading.append_goal_heading(sequence,[0,0,.4],[1,2,1.2])
        self.assertEqual(augmented.shape,(2,64,32))
        torch.testing.assert_close(torch.cat((augmented[:,:8],augmented[:,10:]),dim=1),before,rtol=0,atol=0)
        torch.testing.assert_close(augmented[:,8],torch.zeros(2,32),atol=2e-7,rtol=0)
        torch.testing.assert_close(augmented[:,9],torch.ones(2,32),atol=2e-7,rtol=0)
        torch.testing.assert_close(sequence,before,rtol=0,atol=0)
        rotated=heading.append_goal_heading(sequence,[20,-10,.4+1.1],[-3,4,1.2+1.1])
        torch.testing.assert_close(rotated,augmented,atol=2e-7,rtol=0)

    def test_zero_extra_weights_preserve_existing_nonzero_model(self):
        torch.manual_seed(7)
        original=CandidatePreference(torch.zeros(146),torch.ones(146)).eval()
        changed=heading.extend_model(copy.deepcopy(original)).eval()
        scalar=torch.randn(4,146);sequence=torch.randn(4,62,32)
        left=torch.tensor([0,0,0]);right=torch.tensor([1,2,3])
        augmented=heading.append_goal_heading(sequence,[0,0,.5],[1,2,-.7])
        with torch.no_grad():
            torch.testing.assert_close(original(scalar,sequence,left,right),changed(scalar,augmented,left,right),atol=2e-6,rtol=1e-5)
        self.assertEqual(sum(p.numel()for p in changed.parameters())-sum(p.numel()for p in original.parameters()),144)

    def test_combined_budget_includes_prior_fusion_and_review_allowance(self):
        self.assertEqual(heading.remaining_seconds(19000,20,4,60,5),2196)

    def test_twelve_case_gate_rejects_collision_or_insufficient_gain(self):
        report=dict(rows=[dict(arm='new',success=i<11,collision=False)for i in range(12)],
            metrics=dict(parents=12,gains=['a','b','c'],losses=[],introduced_collisions=[],scenes={}))
        self.assertTrue(heading.stage_breakthrough(report))
        report['rows'][0]['collision']=True
        self.assertFalse(heading.stage_breakthrough(report))
        report['rows'][0]['collision']=False
        report['metrics']['gains'].pop()
        self.assertFalse(heading.stage_breakthrough(report))


if __name__=='__main__':unittest.main()
