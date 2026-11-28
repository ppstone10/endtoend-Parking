import unittest
import torch
from torch.nn import functional as F

from training.robust_candidate_preference import pair_data,weighted_loss,validate_targets,first_middle
from experiments.robust_candidate_learning import eligible


class RobustTargetTests(unittest.TestCase):
    def test_soft_target_is_paired_future_frequency(self):
        features=[[0.]*13 for _ in range(2)]
        features[0][9]=features[1][9]=1.
        def future(a,b):return dict(position=dict(success=a),reflection=dict(success=b))
        group=dict(parent_id='fit',partition='fit',frame=dict(names=['position','reflection'],selected='position',features=features),
            outcomes=[dict(head='position',success=False),dict(head='reflection',success=True)],
            future_outcomes=[future(False,True),future(True,True),future(True,False)])
        _,_,target,weights,class_weights=pair_data([group],'soft')
        torch.testing.assert_close(target,torch.full((1,3),1/3))
        torch.testing.assert_close(weights,torch.ones(1))
        torch.testing.assert_close(class_weights,torch.ones(3))

    def test_one_hot_soft_loss_and_gradient_equal_hard_unreduced_loss(self):
        logits=torch.tensor([[1.,2.,-1.],[-2.,.5,1.],[.2,-.1,.8]],dtype=torch.float64,requires_grad=True)
        labels=torch.tensor([0,1,2]);weights=torch.tensor([.2,.3,.5],dtype=torch.float64)
        class_weights=torch.tensor([2.,.4,3.],dtype=torch.float64)
        onehot=F.one_hot(labels,num_classes=3).to(torch.float64)
        hard=(F.cross_entropy(logits,labels,weight=class_weights,reduction='none')*weights).sum()
        soft=weighted_loss(logits,onehot,weights,class_weights)
        torch.testing.assert_close(hard,soft,atol=1e-12,rtol=0)
        torch.testing.assert_close(torch.autograd.grad(hard,logits,retain_graph=True)[0],torch.autograd.grad(soft,logits)[0],atol=1e-12,rtol=0)

    def test_soft_ce_is_mean_of_the_three_weighted_future_losses(self):
        logits=torch.tensor([[.2,.3,.4]],dtype=torch.float64,requires_grad=True)
        weights=torch.ones(1,dtype=torch.float64);classes=torch.tensor([2.,.5,3.],dtype=torch.float64)
        soft=weighted_loss(logits,torch.full((1,3),1/3,dtype=torch.float64),weights,classes)
        expected=sum(F.cross_entropy(logits,torch.tensor([i]),weight=classes,reduction='none')[0]for i in range(3))/3
        torch.testing.assert_close(soft,expected,atol=1e-12,rtol=0)

    def test_probabilities_and_fixed_query_subset_are_validated(self):
        with self.assertRaises(ValueError):validate_targets(torch.tensor([[.5,.5,.5]]))
        with self.assertRaises(ValueError):validate_targets(torch.tensor([[1.,-.1,.1]]))
        groups=[dict(parent_id=p,frame=dict(step=s))for p in ('a','b')for s in (0,50,80,90)]
        self.assertEqual([(g['parent_id'],g['frame']['step'])for g in first_middle(groups)],[('a',0),('a',50),('b',0),('b',50)])

    def test_soft_must_beat_both_original_and_hard_control_without_new_collision(self):
        soft=dict(arrived=97,recovered_parent_ids=['a','b'],introduced_parent_ids=[],scenes={})
        self.assertTrue(eligible(soft,dict(arrived=95),dict(arrived=92)))
        self.assertFalse(eligible(soft,dict(arrived=96),dict(arrived=92)))
        soft['introduced_parent_ids']=['unsafe']
        self.assertFalse(eligible(soft,dict(arrived=90),dict(arrived=92)))


if __name__=='__main__':unittest.main()
