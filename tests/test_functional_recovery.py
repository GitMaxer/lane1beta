import unittest
import numpy as np
from ziwago.scco.functional_recovery import RecoveryCost,fit_policy

class RecoveryTests(unittest.TestCase):
    def model(self):
        x=np.tile([.8,.7,.2,.1,.3],(40,1));x[20:,1]=.2
        c=np.array([[1,0,0]]*20+[[0,1,1]]*20);a=np.ones_like(c)
        return x,fit_policy(x,c,a,cost=RecoveryCost(abstain=.5,tick=.002,max_ticks=100))
    def test_selects_recovery_from_prior_outcomes(self):
        x,m=self.model();p=m.choose(x,[[0,48,72]]*len(x),np.ones(len(x)))
        self.assertTrue(np.all(p[:20]=='accept'));self.assertTrue(np.all(p[20:]=='repeat'))
    def test_budget_and_phase_fail_closed(self):
        x,m=self.model();p=m.choose(x[[0,20,20]],[[0,48,72],[0,101,125],[0,48,72]],[False,True,False]);self.assertEqual(p.tolist(),['abstain']*3)
    def test_cost_of_awake_errors_and_abstention(self):
        c=RecoveryCost();self.assertAlmostEqual(c.utility(True,True,24),-.048);self.assertAlmostEqual(c.utility(False,True,24),-1.048);self.assertAlmostEqual(c.utility(True,False,24),-.398)
    def test_cost_can_make_recovery_unattractive(self):
        x,m=self.model();p=m.choose(x[20:21],[[0,100,100]],[True]);self.assertEqual(p[0],'repeat');self.assertFalse(m.weights.flags.writeable)
        c=RecoveryCost(tick=1);z=fit_policy(x,np.array([[1,0,0]]*20+[[0,1,1]]*20),np.ones((40,3)),cost=c);self.assertEqual(z.choose(x[20:21],[[0,48,72]],[True])[0],'abstain')
    def test_invalid_inputs(self):
        x,m=self.model()
        for t in ([[1,2,3]],[[0,-1,2]],[[0,1.5,2]]):
            with self.assertRaises(ValueError):m.choose(x[:1],t,[True])
        with self.assertRaises(ValueError):RecoveryCost(tick=-1)
        with self.assertRaises(ValueError):fit_policy(x,np.zeros((40,2)),np.zeros((40,2)))
