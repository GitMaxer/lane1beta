import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .branch_trust_region import BranchTrustRegion
from .branch_local_credit import measured_voltage
class TestBranchRegion(unittest.TestCase):
    def test_radius_anchored(self):
        tree=DendriticTree(32,320,7,seed=102);g=torch.Generator().manual_seed(1021)
        old=[torch.randn((1,320),generator=g)*.4 for _ in range(12)]
        w=tree.w_syn.clone();guard=BranchTrustRegion(tree,old,.025)
        x=old[0];y=measured_voltage(tree,x)+1.
        writes=sum(guard.step(tree,x,y,eta=.02)[1] for _ in range(80))
        self.assertGreater(writes,0);self.assertLessEqual(guard.drift(tree,w),.025002)
        self.assertTrue(torch.equal(tree.w_syn[:,:64],w[:,:64]))
        self.assertTrue(all(0<=a<=1 for a in guard.last_fractions))
