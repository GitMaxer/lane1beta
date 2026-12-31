import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .grouped_dendritic_field import GroupedDendrites
class TestGrouped(unittest.TestCase):
    def test_partition_and_nominal_zero_rich(self):
        d=DendriticTree(32,320,7,seed=87101);g=GroupedDendrites(d,4)
        self.assertEqual(g.syn_slots(),d.w_syn[:,64:].numel())
        x=torch.randn(1,320);x[:,64:]=0;s=torch.zeros(1,32)
        d.reset_state(1);g.reset_state(1)
        for _ in range(3):
            a=d.step(x,s);b=g.step(x,s)
            torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
            torch.testing.assert_close(d.branch_v,g.branch_v,rtol=1e-6,atol=1e-6)
        self.assertEqual(g.branch_v.shape,(1,32,7))
