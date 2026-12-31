import unittest
import torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite
class WidenTest(unittest.TestCase):
    def test_native_prefix_and_physical_difference(self):
        torch.set_num_threads(1);stock=DendriticTree(32,64,seed=31101);g=torch.Generator().manual_seed(7);z=torch.randn(256,generator=g);x=torch.randn(1,64,generator=g);s=torch.zeros(1,32)
        a=WidenedDendrite(stock,z,seed=31111,gain=.75);b=WidenedDendrite(stock,-z,seed=31111,gain=.75)
        self.assertEqual(a.d,320);self.assertTrue(torch.equal(a.w_syn[:,:64],stock.w_syn));self.assertTrue(torch.equal(a.w_syn,b.w_syn));self.assertFalse(torch.equal(a.step(x,s),b.step(x,s)))
        with self.assertRaises(RuntimeError):a.learn(error=s,x_in=x)
