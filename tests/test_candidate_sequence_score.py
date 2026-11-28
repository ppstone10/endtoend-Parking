import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from training.candidate_sequence_inputs import native_sample_indices,world_to_ego,sample_current_bev,candidate_sequence
from training import candidate_sequence_fit as fit
from training import candidate_preference as preference


class CandidateSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_pixel_center_and_asymmetric_extent_match_sensor_axes(self):
        bev = np.zeros((5,6,4),np.float32)
        bev[0,2,1] = 1
        # front=4,back=2,left=3,right=1,res=1 -> cell (2,1) center (1.5,.5).
        sampled = sample_current_bev(bev,(4,2,3,1),np.array([[1.5,.5,0]],np.float32),.2,.2)
        self.assertAlmostEqual(float(sampled[0,0]),1,places=6)
        self.assertAlmostEqual(float(sampled[0,45]),1,places=6)
        wrong = sample_current_bev(bev,(4,2,3,1),np.array([[-1.5,-.5,0]],np.float32),.2,.2)
        self.assertAlmostEqual(float(wrong[0,0]),0,places=6)

    def test_out_of_view_not_encoded_as_known_free_space(self):
        bev = np.zeros((5,8,8),np.float32)
        poses = np.array([[0,0,0],[100,100,0]],np.float32)
        sampled = sample_current_bev(bev,(4,4,4,4),poses,1,1)
        np.testing.assert_array_equal(sampled[0,45:],1)
        np.testing.assert_array_equal(sampled[1,45:],0)
        with self.assertRaises(ValueError):
            sample_current_bev(bev,(4,4,4,4),np.array([[np.nan,0,0]]),1,1)

    def test_world_transform_and_encoder_do_not_repair_reference(self):
        path = np.array([[0,0,0],[1,0,.2],[2,1,.4]],np.float32)
        original = path.copy()
        angle = .7
        rotation = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        transformed = path.copy()
        transformed[:,:2] = path[:,:2]@rotation.T+[4,-3]
        transformed[:,2] += angle
        np.testing.assert_allclose(world_to_ego(transformed,[4,-3,angle]),path,atol=1e-6)
        data = candidate_sequence(path,.2,np.zeros(5),[3,1,0],np.zeros((5,8,8),np.float32),(4,4,4,4),1,1)
        self.assertEqual(tuple(data.shape),(62,32))
        np.testing.assert_array_equal(path,original)
        self.assertAlmostEqual(float(data[4,-1]),2*.2/64,places=7)

    def test_native_indices_keep_dense_prefix_and_original_last_point(self):
        indices = native_sample_indices(320)
        np.testing.assert_array_equal(indices[:16],np.arange(16))
        self.assertEqual(indices[-1],319)
        np.testing.assert_array_equal(native_sample_indices(1),0)
        with self.assertRaises(ValueError):native_sample_indices(0)

    def test_zero_extension_preserves_original_scores_for_all_representations(self):
        torch.manual_seed(2)
        old = nn.Sequential(nn.Linear(13,24),nn.Tanh(),nn.Linear(24,1)).eval()
        group = dict(parent_id='S4-a',partition='fit',context=np.arange(128,dtype=np.float32)/128,
            frame=dict(names=list(fit.old.HEADS[:4]),features=np.ones((4,13),np.float32).tolist()),
            outcomes=[dict() for _ in range(4)])
        head = old,torch.zeros(13),torch.ones(13)
        expected = old(torch.ones(4,13)).sigmoid().detach().numpy().ravel()
        for arm in fit.ARMS:
            model = fit.initialize(arm,[group],head)
            actual = model.risks(group['context'],group['frame']['names'],group['frame']['features'],torch.randn(4,62,32))
            np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=1e-6)

    def test_joint_model_can_use_visible_spatial_evidence(self):
        model = fit.CandidateSequenceScore('bev_joint',torch.zeros(146),torch.ones(146))
        sequence = torch.randn(2,62,32,requires_grad=True)
        output = model(torch.zeros(2,146),sequence)
        output.sum().backward()
        self.assertGreater(float(sequence.grad[:,8:].abs().sum()),0)

    def test_metrics_track_original_reference_and_unsafe_new_choices(self):
        names = list(fit.old.HEADS[:4])
        group = dict(parent_id='S4-a',partition='fit',context=np.zeros(128),sequence=torch.zeros(4,62,32),
            frame=dict(names=names,features=np.zeros((4,13)).tolist(),selected='position'),
            outcomes=[dict(head=n,success=i==0,collision=i!=0) for i,n in enumerate(names)])
        with patch.object(fit.old,'choose_candidate',return_value='reflection'):
            result = fit.metrics(object(),[group])
        self.assertEqual(result['arrived'],0)
        self.assertEqual(result['collision'],1)
        self.assertEqual(result['introduced_parent_ids'],['S4-a'])
        self.assertEqual(result['scenes']['S4']['old_arrived'],1)

    def preference_group(self):
        names=list(fit.old.HEADS[:4])
        features=np.ones((4,13),np.float32)
        return dict(parent_id='S4-a',partition='fit',context=np.zeros(128,np.float32),sequence=torch.zeros(4,62,32),
            frame=dict(names=names,features=features.tolist(),selected='continued'),
            outcomes=[dict(head=n,success=i in (1,3),collision=i not in (1,3)) for i,n in enumerate(names)])

    def test_preference_labels_reference_actual_old_choice(self):
        group=self.preference_group()
        left,right,labels,weights=preference.pair_indices([group])
        self.assertEqual(left.tolist(),[2,2,2])
        self.assertEqual(right.tolist(),[0,1,3])
        self.assertEqual(labels.tolist(),[1,2,2])
        self.assertAlmostEqual(float(weights.sum()),1,places=6)

    def test_zero_preference_keeps_original_non_primary_choice(self):
        group=self.preference_group()
        old=nn.Sequential(nn.Linear(13,24),nn.Tanh(),nn.Linear(24,1))
        model=preference.initialize([group],(old,torch.zeros(13),torch.ones(13)))
        self.assertEqual(model.choose(group),'continued')
        metrics=preference.metrics(model,[group])
        self.assertEqual(metrics['switches'],0)
        self.assertEqual(metrics['introduced'],0)


if __name__=='__main__':unittest.main()
