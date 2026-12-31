import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite
from .layered_dendrite import LayeredDendrite,grow_native,train_extra
from .branch_local_credit import measured_voltage

class TestGrowth(unittest.TestCase):
    def test_exact_old_path_and_warm_switch(self):
        gen=torch.Generator().manual_seed(112);stock=DendriticTree(32,64,7,seed=112);z=torch.randn(256,generator=gen);r=torch.randn(256,generator=gen)
        old=WidenedDendrite(stock,z,seed=1121,gain=1.);new=LayeredDendrite(stock,z,seed=1121,gain=1.,extra=None,extra_seed=1122)
        x=torch.randn(1,64,generator=gen);s=torch.zeros(1,32)
        new.extra_w=torch.randn(new.extra_w.shape,generator=gen)*.1*(torch.arange(new.k)[:,None]==new.extra_mask[None,:])
        for _ in range(20):
            self.assertTrue(torch.equal(old.step(x,s),new.step(x,s)));self.assertTrue(torch.equal(old.branch_v,new.branch_v))
        b=new.branch_v.clone();new.select_extra(r);self.assertTrue(torch.equal(b,new.branch_v));new.step(x,s)
        self.assertFalse(torch.equal(old.branch_v,new.branch_v))
        b=new.branch_v.clone();new.select_extra(None);self.assertTrue(torch.equal(b,new.branch_v))
        self.assertTrue(torch.equal(new.w_syn,old.w_syn));self.assertEqual(new.d,320)
    def test_only_new_weights_train(self):
        a=DendriticTree(32,320,7,seed=112);b=grow_native(a,1121);x=torch.randn(1,576);y=measured_voltage(b,x)+.4
        for _ in range(15):train_extra(b,x,y)
        self.assertTrue(torch.equal(a.w_syn,b.w_syn[:,:320]));self.assertTrue(torch.equal(a.mask,b.mask[:320]));self.assertGreater(float(b.w_syn[:,320:].abs().sum()),0)
