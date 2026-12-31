import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .grouped_widened_dendrite import GroupedWidenedDendrite
class TestWarmGroup(unittest.TestCase):
    def test_exact_warm_prefix_and_state(self):
        d=DendriticTree(32,64,7,seed=91);x=torch.ones(1,64)*.125;s=torch.zeros(1,32);ap=torch.full((1,32),-65.)
        for _ in range(5):d.step(x,s,ap)
        g=GroupedWidenedDendrite(d,torch.arange(256,dtype=torch.float32)+1,seed=92,gain=2.,groups=4)
        self.assertTrue(torch.equal(g.branch_v,d.branch_v));self.assertTrue(torch.equal(g.bap_time,d.bap_time));self.assertTrue(torch.equal(g.w_syn[:,:64],d.w_syn));r=[]
        q=g.step(x,s,ap,plateau_receipt=r)
        self.assertEqual(q.shape,(1,32));self.assertEqual(r[0].shape,(1,32,7));self.assertEqual(g.microfields.syn_slots(),7*256)
