import unittest,torch
from ziwago.core.dendrite import DendriticTree
from .branch_local_credit import measured_voltage
from .compact_chart_guard import CompactChartGuard
from .grouped_physical_solve import fit_grouped_branch
class TestGroupedSolve(unittest.TestCase):
    def test_group_disjoint_and_anchor(self):
        gen=torch.Generator().manual_seed(114);t=DendriticTree(32,320,7,seed=114)
        old=[torch.randn(1,320,generator=gen)*.1 for _ in range(5)];g=CompactChartGuard(t,old,source_pin='current');before=t.w_syn.clone()
        new=[torch.randn(1,320,generator=gen)*.1 for _ in range(8)];targets=[measured_voltage(t,x)+.4 for x in new]
        with self.assertRaises(ValueError):fit_grouped_branch(t,new,targets,[0]*8,g,expected_source='current')
        self.assertTrue(torch.equal(before,t.w_syn))
        result=fit_grouped_branch(t,new,targets,[0,0,1,1,2,2,3,3],g,expected_source='current')
        self.assertEqual(result['folds'],4);self.assertLessEqual(result['cal_voltage'],result['cal_baseline']);self.assertLessEqual(result['train_voltage_after'],result['train_voltage_before']);self.assertLessEqual(result['certificate'],2e-6)
        self.assertTrue(torch.equal(before[:,:64],t.w_syn[:,:64]))
