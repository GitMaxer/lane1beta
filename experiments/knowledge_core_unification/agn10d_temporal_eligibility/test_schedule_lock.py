"""Prototype math contracts only. No native results are imputed."""
import unittest
import numpy as np
from test_agn10b import point,atom
from agn10d_eligibility import EventTrace,RiskLedger,action,HORIZON,MATCH_TOL
from schedule_lock import EventDoseSchedule,locked_no_trace

class ScheduleLock(unittest.TestCase):
    def test_receipt_identity_and_validation(self):
        def row(step,dose):return dict(zone=1,atom=0,step=step,dose=dose)
        path=dict(per_atom=[dict(zone=1,atom=0,dose=.25)],total_dose=.25,
            actions=[row(0,.1),row(2,.15),row(4,0.)])
        s=EventDoseSchedule.from_receipt(path)
        self.assertEqual(s.target(1,0,2),.15);self.assertEqual(s.target(1,0,1),0.)
        with self.assertRaises(TypeError):s.entries[(1,0,0)]=.9
        for bad in ([row(0,.1),row(0,.15)],[row(0,.1),row(4,.15)],[row(0,.1)]):
            with self.assertRaises(ValueError):EventDoseSchedule.from_receipt(path|dict(actions=bad))
    def test_matching_physical_l2_without_trace(self):
        a=atom();p=point(m=np.full(64,-.02));k=np.ones((HORIZON,64))
        t=EventTrace(64);candidate,r=action(p,a,a.risk,a.role,t,RiskLedger(64),0,k,"temporal")
        self.assertGreater(r["dose"],0.)
        no=EventTrace(64,enabled=False);l=RiskLedger(64)
        x,m=locked_no_trace(p,a,a.risk,a.role,no,l,0,k,r["dose"])
        self.assertTrue(m["matched"]);self.assertGreater(m["utility"],0.)
        self.assertLessEqual(abs(m["dose"]-r["dose"]),MATCH_TOL)
        self.assertLess(np.linalg.norm(x.physical(x.direction)-candidate.physical(candidate.direction)),5e-6)
        self.assertAlmostEqual(np.linalg.norm(x.direction),1.,places=10)
        self.assertAlmostEqual(p.c@(x.direction-p.direction),0.,places=10)
    def test_infeasible_target_abstains_not_rounded_down(self):
        a=atom();p=point(m=np.full(64,-.02));k=np.ones((HORIZON,64))
        t=EventTrace(64,enabled=False)
        x,r=locked_no_trace(p,a,a.risk,a.role,t,RiskLedger(64),0,k,.8)
        self.assertFalse(r["matched"]);self.assertEqual(r["dose"],0.)
        np.testing.assert_array_equal(x.direction,p.direction)
    def test_closed_and_zero_cannot_be_forced(self):
        a=atom();k=np.ones((HORIZON,64))
        for p in (point(m=np.full(64,-.02),f=np.zeros(67)),point(m=np.full(64,-.02),budget=0.)):
            t=EventTrace(64,enabled=False)
            x,r=locked_no_trace(p,a,a.risk,a.role,t,RiskLedger(64),0,k,.05)
            self.assertFalse(r["matched"]);self.assertEqual(r["dose"],0.)
    def test_release_refuses_intervention(self):
        a=atom();p=point(m=np.full(64,-.02));k=np.ones((HORIZON,64))
        with self.assertRaises(ValueError):
            locked_no_trace(p,a,a.risk,a.role,EventTrace(64,enabled=False),RiskLedger(64),4,k,.1)

if __name__=="__main__":unittest.main()
