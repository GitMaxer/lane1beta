import unittest
import torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite
from .opponent_dendrite import OpponentDendrite
class OpponentTest(unittest.TestCase):
    def test_signed_differential_stock_prefix(self):
        torch.set_num_threads(1);stock=DendriticTree(32,64,seed=45101);g=torch.Generator().manual_seed(7);z=torch.randn(256,generator=g);x=torch.randn(1,64,generator=g);s=torch.zeros(1,32)
        w=WidenedDendrite(stock,z,seed=45102,gain=2.);extra=(w.mask[64:].clone(),w.w_syn[:,64:].clone());a=OpponentDendrite(stock,z,seed=45103,gain=2.,pretrained=extra);b=OpponentDendrite(stock,-z,seed=45103,gain=2.,pretrained=extra)
        pa=a.step(x,s);pb=b.step(x,s);torch.testing.assert_close(a.rich_delta,-b.rich_delta,rtol=0,atol=0);self.assertTrue(torch.equal(a.w_syn,stock.w_syn));self.assertTrue(torch.equal(a.plus.w_syn,b.minus.w_syn));self.assertTrue(bool((pa>=0).all() and (pa<=8).all() and (pb>=0).all() and (pb<=8).all()));a.apply_theta_ca_shift(1.);self.assertEqual(a.plus.theta_ca,a.theta_ca)
        with self.assertRaises(RuntimeError):a.learn(error=s,x_in=x)
