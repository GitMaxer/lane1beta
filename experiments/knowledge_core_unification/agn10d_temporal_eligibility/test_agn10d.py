"""Contracts only; not evidence of acquisition."""
import unittest
import numpy as np
from test_agn10b import point,atom
from agn10b_transport import Stable
from agn10c_temporal import Spec,DOSE,HORIZON,ACTION_TICKS
from agn10d_eligibility import EventTrace,RiskLedger,EventEpisode,action,matched_receipt
from agn10d_native import fit_scale,FIT_REACH_PHASES,paired_doses,specs_for

class EventIndexed(unittest.TestCase):
    def test_gap_is_physical_and_decay(self):
        q=np.array([1.,-1.]);f=np.array([1.,0.]);op=np.ones(2,bool)
        t=EventTrace(2);self.assertEqual(t.antecedent(q,f,0,op).sum(),0)
        t.settle([-1.,1.],[1.,1.],op)
        np.testing.assert_allclose(t.antecedent(q,f,2,op),np.full(2,.35*.65**2))
        self.assertEqual(t.stats["elapsed_ticks"],2)
        t.settle([-1.,1.],[1.,1.],op)
        self.assertEqual(t.antecedent(q,f,6,op).sum(),0)
        self.assertEqual(t.stats["trace_reason"],"expired")
    def test_no_stale_sign_role_zero_or_closed(self):
        q=np.array([1.,-1.]);f=np.array([1.,0.]);op=np.ones(2,bool)
        for qq,ff,oo in ((-q,f,op),(q,np.array([0.,1.]),op),(q*0,f,op),(q,f,~op)):
            t=EventTrace(2);t.antecedent(q,f,0,op);t.settle([-1.,1.],[1.,1.],op)
            self.assertEqual(t.antecedent(qq,ff,1,oo).sum(),0)
    def test_predecessor_closed_cannot_credit(self):
        t=EventTrace(2);q=np.array([1.,-1.]);f=np.array([1.,0.])
        t.antecedent(q,f,0,[False,True]);t.settle([-1.,1.],[1.,1.],[True,True])
        self.assertEqual(t.antecedent(q,f,1,[True,True])[0],0.)
    def test_no_trace_ablation(self):
        t=EventTrace(1,enabled=False);q=np.ones(1)
        t.antecedent(q,q,0);t.settle([-1.],[1.],[True])
        self.assertEqual(t.antecedent(q,q,1).sum(),0)
        self.assertFalse(t.stats["trace_enabled"])
    def test_measured_cap_never_overspent(self):
        p=point(m=np.full(64,-.02));a=atom();t=EventTrace(64,target=.03);ledger=RiskLedger(64)
        for i in range(HORIZON):
            x,r=action(p,a,a.risk,a.role,t,ledger,i,np.ones((HORIZON,64)),"pulse")
            t.settle(x.expected(x.physical(x.direction)),p.width,p.opened)
            if i>=ACTION_TICKS:self.assertEqual(r["dose"],0.)
        self.assertGreater(t.spent,0.)
        self.assertLessEqual(t.spent,.030002+1e-7)
        self.assertEqual(t.calls,1)
    def test_release_and_common_bounds_all_arms(self):
        p=point(m=np.full(64,-.02));a=atom();s=Stable(64)
        for arm,specs in specs_for([s],[a],47).items():
            if arm=="base":continue
            ep=EventEpisode(specs,arm)
            for i in range(HORIZON):
                x,r=ep.transport(p,0,i,np.ones((HORIZON,64)))
                ep.settle({0:dict(margin=x.expected(x.physical(x.direction)),open=p.opened)})
                self.assertAlmostEqual(np.linalg.norm(x.direction),1.,places=10)
            summary=ep.summary()
            self.assertLessEqual(summary["total_dose"],DOSE+1e-7)
            self.assertTrue(all(not r["dose"] for r in summary["actions"] if r["step"]>=ACTION_TICKS))
            self.assertTrue(all(r["settled_unmet"]>=0 for r in summary["actions"]))

class Risk(unittest.TestCase):
    def test_persistent_guard_and_shared_debit(self):
        p=point(m=np.full(64,.5));ledger=RiskLedger(64);risk=np.zeros(64,bool);risk[2]=True
        t=ledger.prepare(p,np.ones(64),risk,np.zeros(64,bool))
        self.assertTrue(t.risk[2])
        ledger.commit(np.where(risk,ledger.limit[2]+.01,0.))
        t=ledger.prepare(p,-np.ones(64),risk*False,risk*False)
        self.assertTrue(t.risk[2]);self.assertIsNone(ledger.debit(t,t.base,np.ones(64)))

class Calibration(unittest.TestCase):
    def test_fit_validation_split(self):
        data={ph:[.5]*8 for ph in FIT_REACH_PHASES}
        self.assertEqual(fit_scale(data)["scale"],.5)
        data[FIT_REACH_PHASES[-1]]=[0.]*8
        self.assertFalse(fit_scale(data)["accepted"])
        self.assertEqual(fit_scale(data)["scale"],0.)
        self.assertEqual(fit_scale({})["scale"],0.)
    def test_atom_matching_not_aggregate(self):
        def path(a,b):return dict(total_dose=a+b,per_atom=[dict(zone=0,atom=0,dose=a),dict(zone=1,atom=0,dose=b)])
        self.assertFalse(matched_receipt(path(.1,.2),path(.2,.1))["exact"])
        self.assertTrue(matched_receipt(path(.1,.2),path(.1,.2))["exact"])
        self.assertFalse(matched_receipt(path(0.,0.),path(0.,0.))["positive"])

if __name__=="__main__":unittest.main()
