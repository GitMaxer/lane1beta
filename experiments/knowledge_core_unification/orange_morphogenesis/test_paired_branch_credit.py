import unittest,torch
from .paired_branch_credit import train_pair
from .local_dendritic_intervention import Receiver
class TestPairCredit(unittest.TestCase):
    def test_prefix_and_zero_contrast(self):
        r=Receiver(256,123);t=r.trees[1];old=t.w_syn.clone();x=torch.ones((1,t.d))*.1
        # Identical input/target pairs have zero pure contrast update.
        target=torch.zeros((1,t.k));train_pair(t,x,x,target,target,contrast=1.)
        self.assertTrue(torch.equal(old,t.w_syn))
        train_pair(t,x,x,target,target,contrast=0.)
        self.assertTrue(torch.equal(old[:,:64],t.w_syn[:,:64]))
