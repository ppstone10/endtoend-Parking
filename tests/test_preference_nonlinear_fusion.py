import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import torch

from experiments import preference_nonlinear_fusion as fusion
from experiments.preference_nonlinear_fusion import fused_model,remaining_budget,development_eligible,stage_breakthrough


class NonlinearFusionTests(unittest.TestCase):
    def test_initialization_preserves_branches_and_checkpoint_roundtrip(self):
        original=fusion.preference.CandidatePreference(torch.zeros(146),torch.ones(146))
        with patch.object(fusion,'ORIGINAL_INITIALIZE',return_value=original):
            model=fusion.initialize_fused([],None)
        for key,value in original.state_dict().items():
            if not key.startswith('candidate.output.'):
                torch.testing.assert_close(model.state_dict()[key],value,rtol=0,atol=0)
        with torch.no_grad():model.candidate.output[2].weight.fill_(.1)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.pt'
            fusion.save_model(path,model,[dict(parent_id='fit-parent')])
            restored=fusion.reload_model(path)
            for key,value in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key],value,rtol=0,atol=0)

    def test_zero_readout_keeps_original_and_fusion_can_express_interaction(self):
        model=fused_model(torch.zeros(146),torch.ones(146))
        values=model(torch.randn(4,146),torch.randn(4,62,32),torch.tensor([0,0]),torch.tensor([1,2]))
        torch.testing.assert_close(values,torch.tensor([[0.,2.,0.],[0.,2.,0.]]))
        readout=model.candidate.output
        with torch.no_grad():
            for p in readout.parameters():p.zero_()
            readout[0].weight[0,0]=readout[0].weight[0,24]=1.
            readout[2].weight[0,0]=1.
        inputs=torch.zeros(4,72)
        inputs[1,0]=1.
        inputs[2,24]=1.
        inputs[3,0]=inputs[3,24]=1.
        outputs=readout(inputs)[:,0]
        self.assertGreater(float(abs(outputs[3]-outputs[1]-outputs[2]+outputs[0]).detach()),.1)

    def test_budget_cannot_reset_after_secondary_confirmation(self):
        self.assertEqual(remaining_budget(10000,2390,20,0),-10)
        self.assertLessEqual(remaining_budget(32000,100,30,5),265)

    def test_development_needs_gain_over_corrected_additive_control(self):
        metrics=dict(arrived=108,recovered_parent_ids=['a','b','c','d'],introduced_parent_ids=[],scenes={})
        self.assertTrue(development_eligible(metrics,dict(arrived=100),dict(arrived=104)))
        self.assertFalse(development_eligible(metrics,dict(arrived=100),dict(arrived=105)))

    def test_fresh_normal_gate_does_not_accept_collision_or_small_gain(self):
        rows=[dict(arm='new',success=i<15,collision=False)for i in range(16)]
        report=dict(rows=rows,metrics=dict(parents=16,gains=['a','b','c','d'],losses=[],introduced_collisions=[],scenes={}))
        self.assertTrue(stage_breakthrough(report))
        rows[0]['collision']=True
        self.assertFalse(stage_breakthrough(report))
        rows[0]['collision']=False
        report['metrics']['gains'].pop()
        self.assertFalse(stage_breakthrough(report))


if __name__=='__main__':unittest.main()
