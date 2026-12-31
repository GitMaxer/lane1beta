import unittest,torch,copy
from .fractional_basal_center import fractional_center_context
from ziwago.core.dendrite import DendriticTree
class TestFractionalCenter(unittest.TestCase):
    def test_exact_native_endpoints_and_branch_credit(self):
        a=DendriticTree(8,16,seed=322);b=copy.deepcopy(a);c=copy.deepcopy(a);b.center_basal_drive=True;u=torch.randn(1,16,generator=torch.Generator().manual_seed(7));sp=torch.zeros(1,8);ap=torch.full((1,8),-50.);b0=b.step(u,sp,apical_potential=ap);a0=a.step(u,sp,apical_potential=ap);c.orange_center_fraction=1.
        with fractional_center_context(DendriticTree):c0=c.step(u,sp,apical_potential=ap)
        self.assertTrue(torch.equal(c0,b0));self.assertTrue(torch.equal(c._last_branch_act,b._last_branch_act));self.assertTrue(torch.equal(c._last_somatic_pred,b._last_somatic_pred));self.assertTrue(torch.equal(c.branch_v,b.branch_v));self.assertTrue(torch.equal(c.plateau,b.plateau));d=copy.deepcopy(a);e=copy.deepcopy(a);e.orange_center_fraction=0.;g=d.step(u,sp,apical_potential=ap)
        with fractional_center_context(DendriticTree):g2=e.step(u,sp,apical_potential=ap)
        self.assertTrue(torch.equal(g,g2));self.assertTrue(torch.equal(e._last_branch_act,d._last_branch_act));c=copy.deepcopy(a);c.orange_center_fraction=.5
        with fractional_center_context(DendriticTree):
            c.step(u,sp,apical_potential=ap);c.orange_center_fraction=1.1
            with self.assertRaises(ValueError):c.step(u,sp,apical_potential=ap)
