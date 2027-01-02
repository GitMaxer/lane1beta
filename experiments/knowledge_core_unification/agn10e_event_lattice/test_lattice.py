"""Numerical contract tests; these do not substitute for native qualification."""
import unittest
import numpy as np
from test_agn10b import point,atom
from agn10b_transport import Stable
from agn10c_temporal import Spec
from lattice import LatticeEpisode,Graph,RemoteReserve,Samples,match,TRAIN,CHECK,EPS
from receptor import DIM

F=np.eye(DIM)[0]
K=np.ones((6,64))
def pnt(m=-.05,f=F,budget=1.):
    return point(m=np.full(64,m),f=f,budget=budget)

def step(ep,p,z,t):
    new,reports=ep.transport(p,z,t,K)
    ep.settle({z:dict(margin=new.expected(new.physical(new.direction)),open=np.ones(64,bool))})
    return new,reports[0]

def mk(arm,quantum=.025,atoms=None,graph=None):
    atoms=atoms or [atom()]
    return LatticeEpisode([Spec(Stable(64),a) for a in atoms],arm,quantum,graph)

class Contract(unittest.TestCase):
    def test_exact_native_fp32_chord_or_abstain(self):
        ep=mk("temporal");p=pnt();x,r=step(ep,p,0,0)
        self.assertGreater(r["dose"],0.)
        self.assertAlmostEqual(r["dose"],.025,places=6)
        self.assertAlmostEqual(r["dose"],np.linalg.norm(x.physical(x.direction).astype(float)-p.physical(p.direction)),places=12)
        self.assertTrue(r["guard_updated"]);self.assertGreater(r["utility"],0.)
    def test_synchronized_zero_and_schedule_off(self):
        role=np.zeros(64,bool);role[0]=True
        a=atom(witness=role)
        eps=[mk(arm,atoms=[a]) for arm in ("temporal","no_trace","pulse","spread","metric")]
        for ep in eps:
            # Zero receiver still marks uncertain role witness protected.
            _,r=step(ep,pnt(f=np.eye(DIM)[1]),0,0)
            self.assertEqual(r["reason"],"zero_response");self.assertTrue(r["guard_updated"])
            self.assertTrue(ep.ledgers[0].protected[0])
            self.assertEqual(r["dose"],0.)
        pulse=mk("pulse")
        _,r=step(pulse,pnt(),0,0);self.assertGreater(r["dose"],0.)
        _,r=step(pulse,pnt(),0,1)
        self.assertEqual(r["reason"],"schedule_off");self.assertTrue(r["guard_updated"])
        self.assertEqual(pulse.traces[0][0].last,1)
    def test_release_and_metabolic(self):
        ep=mk("temporal");_,r=step(ep,pnt(budget=0),0,0);self.assertEqual(r["dose"],0.)
        _,r=step(ep,pnt(),0,4)
        self.assertEqual(r["dose"],0.);self.assertEqual(r["reason"],"release")
        self.assertTrue(r["guard_updated"])
    def test_graph_no_future_zero_or_wrong_sign(self):
        g=Graph({(0,1,1,0,1):.5})
        q=np.zeros(64);q[0]=1;on=q>0
        self.assertEqual(g.modulation(1,2,q,F,on,{(0,2):(.1,F)}).sum(),0)
        self.assertEqual(g.modulation(1,2,q,F,on,{(0,1):(.1,F)}).sum(),.5)
        self.assertEqual(g.modulation(1,2,-q,F,on,{(0,1):(.1,F)}).sum(),0)
        self.assertEqual(g.modulation(1,2,q*0,F,on,{(0,1):(.1,F)}).sum(),0)
        self.assertEqual(g.modulation(1,2,q,np.eye(DIM)[1],on,{(0,1):(.1,F)}).sum(),0)
    def test_remote_reserve_unknown_and_cumulative(self):
        harm=np.zeros(64);harm[0]=1
        g=RemoteReserve(Graph(harm={(0,1):harm}))
        self.assertIsNone(g.prepare(0,.01))
        protect=harm>0
        g.settle(1,np.full(64,.1),np.ones(64),protect)
        d=g.prepare(0,.03);self.assertIsNotNone(d);g.commit(d)
        self.assertIsNone(g.prepare(0,.03))
        # Later strong margin cannot undo old debit or loosen prior bound.
        g.settle(1,np.full(64,.5),np.ones(64),protect)
        self.assertIsNone(g.prepare(0,.03))
    def test_fit_strata(self):
        s=Samples();k=(0,1,1,0,1)
        s.rows[k]=[(p,.5) for p in TRAIN]
        self.assertEqual(s.fit()[1]["qualified_signed_cells"],0)
        s.rows[k].extend((p,.4) for p in CHECK)
        self.assertEqual(s.fit()[1]["qualified_signed_cells"],1)
        s.rows[k].append((CHECK[1],-1.))
        self.assertEqual(s.fit()[1]["qualified_signed_cells"],0)
    def test_event_dose_vs_timing(self):
        a,b=mk("temporal"),mk("pulse")
        for t in range(6):
            step(a,pnt(),0,t);step(b,pnt(),0,t)
        x,y=a.summary(),b.summary()
        self.assertTrue(match(x,y,False)["exact"])
        self.assertFalse(match(x,y,True)["exact"])
        self.assertTrue(match(x,x,True)["positive"])
        z=mk("temporal");zz=z.summary()
        self.assertFalse(match(zz,zz,True)["positive"])
    def test_persistent_skill_rejected(self):
        s=Stable(64);w,ok,_=s.witness.extend([F]);self.assertTrue(ok)
        with self.assertRaises(ValueError):LatticeEpisode([Spec(s.append(atom(),w))],"temporal",.025)

if __name__=="__main__":unittest.main()
