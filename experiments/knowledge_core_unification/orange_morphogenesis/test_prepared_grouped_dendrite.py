import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .grouped_widened_dendrite import GroupedWidenedDendrite
from .prepared_grouped_dendrite import PreparedGroupedDendrite

class TestPreparedGrouped(unittest.TestCase):
    def test_exact_and_invalidation(self):
        d=DendriticTree(32,64,7,seed=97)
        r=torch.randn(256,generator=torch.Generator().manual_seed(971))
        a=GroupedWidenedDendrite(d,r,seed=972,gain=2.,groups=4)
        b=PreparedGroupedDendrite(d,r,seed=972,gain=2.,groups=4)
        for i in range(24):
            x=torch.randn(1,64);s=(torch.rand(1,32)>.9).float();ap=torch.randn(1,32)*4-63;ra=[];rb=[]
            self.assertTrue(torch.equal(a.step(x,s,ap,plateau_receipt=ra),b.step(x,s,ap,plateau_receipt=rb)))
            self.assertTrue(torch.equal(ra[0],rb[0]))
            for k in ('branch_v','plateau','bap_time','bursts','_last_branch_act','_last_on','_last_somatic_pred'):
                self.assertTrue(torch.equal(getattr(a,k),getattr(b,k)),k)
        b.rich.add_(.01)
        with self.assertRaises(RuntimeError):b.step(x,s,ap)
        b.prepare();b.step(x,s,ap)
        b.microfields.shards[0].copy_(b.microfields.shards[1])
        with self.assertRaises(RuntimeError):b.step(x,s,ap)
        b.microfields.match_energy=True
        with self.assertRaises(ValueError):b.prepare()
