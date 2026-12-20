import unittest
import numpy as np
from ziwago.scco.selective_recovery import fit_policy,RecoveryBudget
from ziwago.scco.functional_recovery import RecoveryCost

class SelectiveTests(unittest.TestCase):
    def setUp(self):
        self.x=np.tile([.7,.6,.1,.4,.3,.1,.8],(80,1));self.x[40:,5:]=[.8,.1]
        self.c=np.array([[0,1,0,1]]*40+[[0,0,1,1]]*40);self.a=np.ones_like(self.c)
        self.m=fit_policy(self.x,self.c,self.a);self.t=[[0,12,12,72]]*80
    def test_selects_targeted_action(self):
        p=self.m.choose(self.x,self.t,[True]*80,[72]*80)
        self.assertTrue(np.all(p[:40]=='first'));self.assertTrue(np.all(p[40:]=='second'))
    def test_phase_release_and_budget(self):
        x=self.x[:3].copy();x[1,1]=.1
        p=self.m.choose(x,self.t[:3],[False,True,True],[72,72,11]);self.assertEqual(p.tolist(),['abstain']*3)
    def test_full_exclusion(self):
        m=fit_policy(self.x,np.tile([0,0,0,1],(80,1)),self.a)
        self.assertEqual(m.choose(self.x[:1],self.t[:1],[True],[72])[0],'full')
        self.assertEqual(m.choose(self.x[:1],self.t[:1],[True],[72],allow_full=False)[0],'abstain')
    def test_budget_atomic_charge(self):
        b=RecoveryBudget(24);b.charge(12);self.assertEqual(b.remaining,12)
        with self.assertRaises(ValueError):b.charge(13)
        self.assertEqual(b.spent,12);b.charge(12);self.assertEqual(b.remaining,0)
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):self.m.choose(self.x[:1],[[0,1,12,72]],[True],[72])
        with self.assertRaises(ValueError):self.m.choose(self.x[:1],self.t[:1],[True],[1.5])
        with self.assertRaises(ValueError):fit_policy(self.x,self.c,self.a,min_release=2)
        self.assertFalse(self.m.weights.flags.writeable)
