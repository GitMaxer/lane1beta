import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .branch_subspace_guard import BranchGuard
from .branch_local_credit import measured_voltage
class TestBranchGuard(unittest.TestCase):
    def test_old_anchors_and_new_updates(self):
        tree=DendriticTree(32,320,7,seed=101);g=torch.Generator().manual_seed(1011)
        old=[torch.randn((1,320),generator=g)*.2 for _ in range(10)];guard=BranchGuard(tree,old);w=tree.w_syn.clone()
        x=torch.randn((1,320),generator=g)*.2;y=measured_voltage(tree,x)+.1
        writes=sum(guard.step(tree,x,y,eta=.005)[1] for _ in range(25))
        self.assertGreater(writes,0);self.assertLessEqual(guard.drift(tree,w),2e-6)
        self.assertTrue(torch.equal(tree.w_syn[:,:64],w[:,:64]))
        tree.mask[64]=(tree.mask[64]+1)%tree.k
        with self.assertRaises(ValueError):guard.step(tree,x,y)
