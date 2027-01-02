"""Pure contracts; not native acquisition evidence."""
import unittest
import numpy as np
from test_agn10b import point,atom,records
from agn10b_transport import Stable
from agn10c_temporal import (frozen_kernel,Trace,action,Episode,Spec,DOSE,HORIZON,ACTION_TICKS)
from agn10c_credit import acquire,temporal_zone,specs_for

class Kernel(unittest.TestCase):
    def test_matrix_power(self):
        r=np.random.default_rng(42)
        for n in (64,128,512):
            qd=r.uniform(.01,.99,n);qs=r.uniform(.01,.99,n);kd=(1-qd)*r.random(n);h=(1-qs)*r.uniform(.1,.9,n)
            K=frozen_kernel(qd,qs,kd,h,HORIZON)
            for i in range(n):
                A=np.array([[qd[i],kd[i]],[h[i]*qd[i],qs[i]+h[i]*kd[i]]]);B=np.array([1.,h[i]])
                dense=np.array([(np.linalg.matrix_power(A,k)@B)[1]/h[i] for k in range(HORIZON)])
                self.assertLess(float(np.max(abs(dense-K[:,i]))),1e-11)
    def test_delay_amplification(self):
        k=frozen_kernel(np.array([.92]),np.array([.90]),np.array([.02]),np.array([.05]),HORIZON)
        self.assertAlmostEqual(k[0,0],1.)
        self.assertGreater(k[-1,0],3.)
    def test_reject_unphysical_kernel(self):
        with self.assertRaises(ValueError):frozen_kernel(np.array([1.]),np.array([.9]),np.array([.2]),np.array([.1]),HORIZON)

class TraceContracts(unittest.TestCase):
    def test_no_stale_context_or_gap(self):
        t=Trace(2);q=np.array([1.,-1.]);f=np.array([1.,0.])
        np.testing.assert_array_equal(t.antecedent(q,f,0),0)
        t.settle([-1.,1.],[1.,1.],[True,True])
        self.assertGreater(t.antecedent(q,f,1).sum(),0)
        t.settle([-1.,1.],[1.,1.],[True,True])
        np.testing.assert_array_equal(t.antecedent(-q,f,2),0)
        t.settle([1.,-1.],[1.,1.],[True,True])
        np.testing.assert_array_equal(t.antecedent(-q,np.array([0.,1.]),3),0)
        t.settle([1.,-1.],[1.,1.],[True,True])
        np.testing.assert_array_equal(t.antecedent(-q,np.array([0.,1.]),5),0)
    def test_settlement_and_budget(self):
        t=Trace(1);t.antecedent(np.ones(1),np.ones(1),0)
        with self.assertRaises(RuntimeError):t.antecedent(np.ones(1),np.ones(1),1)
        t.charge(.3);t.charge(.5)
        with self.assertRaises(RuntimeError):t.charge(.01)
    def test_zero_response_does_not_inherit(self):
        t=Trace(1);t.antecedent(np.ones(1),np.ones(1),0);t.settle([-1.],[1.],[True])
        self.assertEqual(t.antecedent(np.zeros(1),np.ones(1),1).sum(),0)

class Transport(unittest.TestCase):
    def simulate(self,mode):
        m=np.full(64,-.02);p=point(m=m,j=np.linspace(.05,1.,64));a=atom()
        k=np.arange(1,HORIZON+1.)[:,None]*np.ones((1,64));t=Trace(64)
        doses=[]
        for i in range(HORIZON):
            q,r=action(p,a,a.risk,a.role,t,i,k,mode)
            t.settle(q.expected(q.physical(q.direction)),p.width,p.opened)
            doses.append(r["dose"])
            self.assertAlmostEqual(float(np.linalg.norm(q.direction)),1.,places=10)
            self.assertAlmostEqual(float(p.c@(q.direction-p.direction)),0.,places=10)
            self.assertAlmostEqual(float(p.u@(q.direction-p.direction)),0.,places=10)
            self.assertLessEqual(t.spent,DOSE+1e-7)
            if r["dose"]:self.assertGreater(r["utility"],0.)
        self.assertGreater(sum(doses),0)
        self.assertEqual(doses[ACTION_TICKS:],[0.,0.])
        return doses
    def test_all_controls_bound_and_release(self):
        for mode in ("temporal","spread","pulse","late","pullback","shuffled"):
            d=self.simulate(mode)
            if mode=="pulse":self.assertEqual(sum(x>0 for x in d),1)
            if mode=="late":self.assertEqual(d[:ACTION_TICKS-1],[0.]*3)
    def test_closed_and_context_guard(self):
        m=np.full(64,-.02);p=point(m=m);p.opened[0]=False
        a=atom();t=Trace(64);k=np.ones((HORIZON,64))
        q,r=action(p,a,a.risk,a.role,t,0,k,"temporal")
        self.assertEqual(r["dose"],0.)
        p.opened[0]=True;risk=np.zeros(64,bool);risk[0]=True;t=Trace(64)
        q,r=action(p,a,risk,a.role,t,0,k,"temporal")
        self.assertEqual(r["dose"],0.)
    def test_horizon_reach_and_budget(self):
        m=np.full(64,-.02);m[0]=-.5;p=point(m=m);a=atom();k=np.ones((HORIZON,64))*10.;k[0]=1.
        t=Trace(64);q,r=action(p,a,a.risk,a.role,t,0,k,"temporal")
        self.assertGreaterEqual(r["temporal_reachable"],r["one_tick_reachable"])
        self.assertGreater(r["peak_factor"],1.)
    def test_episode_retention_release(self):
        p=point(m=np.full(64,-.02));s=Stable(64);a=atom();ep=Episode([Spec(s,a)])
        for i in range(HORIZON):
            q,r=ep.transport(p,0,i,np.ones((HORIZON,64)))
            ep.settle({0:dict(margin=q.expected(q.physical(q.direction)))})
        z=ep.summary();self.assertLessEqual(z["total_dose"],DOSE+1e-7)
        self.assertEqual(z["offered_cap"],DOSE)
        self.assertTrue(all(x["dose"]==0 for x in z["actions"] if x["step"]>=ACTION_TICKS))
        self.assertEqual(s.rank,0)

class Credit(unittest.TestCase):
    def test_anchor_preferred_and_fallback_abi(self):
        rows=records()
        for r in rows:
            r["step"]=0
            for pair in r["zones"].values():
                for x in pair:x["kernel"]=np.ones((HORIZON,64))
        sel,anchors,legacy,evidence=acquire(rows,[Stable(64)])
        self.assertEqual(evidence[0]["source"],"anchor")
        self.assertEqual(sel[0].receiver.digest(),anchors[0].receiver.digest())
        specs=specs_for([Stable(64)],sel,13)
        self.assertEqual(len(specs),7)
        self.assertEqual(specs["shuffled"][0].rank,specs["temporal"][0].rank)
    def test_temporal_only_credit(self):
        rows=records()
        for r in rows:
            r["step"]=0
            for pair in r["zones"].values():
                for j,x in enumerate(pair):
                    x["kernel"]=np.ones((HORIZON,64))*12.;x["kernel"][0]=1.
                    if r["phase"]==2:
                        m=x["margin"].copy();m[0]=-1.-.2*j;p=point(m,x["feature"])
                        x.update(point=p,margin=m,spikes=m>0,realized=p.expected)
        sel,anchors,_,e=acquire(rows,[Stable(64)])
        self.assertEqual(anchors[0].receiver.rank,0)
        self.assertEqual(sel[0].receiver.rank,1)
        self.assertEqual(e[0]["source"],"temporal")
        self.assertGreater(e[0]["temporal"]["temporal_only"],0)
    def test_temporal_fallback_no_single_phase_teacher(self):
        rows=records()[:2]
        for r in rows:
            r["step"]=0
            for pair in r["zones"].values():
                for x in pair:x["kernel"]=np.ones((HORIZON,64))*10.
        a,e=temporal_zone(rows,0,Stable(64));self.assertEqual(a.receiver.rank,0)

if __name__=="__main__":unittest.main()
