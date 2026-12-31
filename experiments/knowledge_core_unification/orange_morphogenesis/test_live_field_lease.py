import unittest
from types import SimpleNamespace
import torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite
from .live_field_lease import withdraw,physical_image,equal_image
class TestLiveLease(unittest.TestCase):
    def test_continuity_and_no_partial_withdraw(self):
        ds=[DendriticTree(8,64,7,seed=i+10) for i in range(2)]
        ws=[WidenedDendrite(d,torch.arange(256,dtype=torch.float32)+1,seed=i+20,gain=2.) for i,d in enumerate(ds)]
        cs=[SimpleNamespace(dendrite=w) for w in ws]
        x=torch.ones((1,64))*.125;s=torch.zeros((1,8))
        for _ in range(7):
            for w in ws:w.step(x,s)
        img=[physical_image(w) for w in ws]
        cs[1].dendrite=ds[1]
        with self.assertRaises(ValueError):withdraw(cs,ds,ws)
        self.assertIs(cs[0].dendrite,ws[0])
        cs[1].dendrite=ws[1];withdraw(cs,ds,ws)
        for c,d,v in zip(cs,ds,img):
            self.assertIs(c.dendrite,d);self.assertTrue(equal_image(physical_image(d),v))
        # No alias to previous extended branch voltage.
        ws[0].branch_v.add_(1.);self.assertTrue(equal_image(physical_image(ds[0]),img[0]))
