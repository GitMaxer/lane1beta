import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .apical_context_dendrite import ApicalContextDendrite
class TestApicalContext(unittest.TestCase):
    def test_native_basal_frozen_and_context_physical(self):
        d=DendriticTree(8,64,7,seed=7);d.reset_state(1);m=ApicalContextDendrite(d,torch.arange(256,dtype=torch.float32)+1,seed=8,gain=2.)
        x=torch.ones((1,64))*.125;s=torch.zeros((1,8));p=torch.full((1,8),-70.)
        out=m.step(x,s,p)
        self.assertEqual(out.shape,(1,8));self.assertTrue(torch.equal(m.w_syn,d.w_syn));self.assertTrue(bool(torch.any(m.context.branch_v!=-70.)))
