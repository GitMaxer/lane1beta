import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .branch_local_credit import measured_voltage
from .compact_chart_guard import CompactChartGuard
from .protected_branch_solve import inverse_voltage,fit_protected_branch

class TestSolve(unittest.TestCase):
    def test_inverse_and_guard(self):
        gen=torch.Generator().manual_seed(113);t=DendriticTree(32,320,7,seed=113);q=torch.randn(1,320,generator=gen)*.1
        y=measured_voltage(t,q);raw,clip=inverse_voltage(t,y)
        expected=q.double()@(t.w_syn.double()*(torch.arange(t.k)[:,None]==t.mask[None,:])).T
        self.assertLess(float((raw-expected).abs().max()),1e-5);self.assertEqual(clip,0)
        old=[torch.randn(1,320,generator=gen)*.1 for _ in range(5)];g=CompactChartGuard(t,old,source_pin='current');before=t.w_syn.clone()
        new=[torch.randn(1,320,generator=gen)*.1 for _ in range(8)];targets=[measured_voltage(t,x)+.4 for x in new]
        with self.assertRaises(ValueError):fit_protected_branch(t,new,targets,g,expected_source='stale')
        self.assertTrue(torch.equal(before,t.w_syn))
        result=fit_protected_branch(t,new,targets,g,expected_source='current')
        self.assertLess(result['train_voltage_after'],result['train_voltage_before']);self.assertLessEqual(result['certificate'],2e-6)
        self.assertTrue(torch.equal(before[:,:64],t.w_syn[:,:64]))
