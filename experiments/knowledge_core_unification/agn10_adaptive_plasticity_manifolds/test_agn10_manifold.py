"""Synthetic operator contracts, not evidence of native acquisition."""
import json,unittest
import numpy as np
from receptor import Receiver,DIM
from eligibility import permute_delta
from agn10_manifold import Atom,Stable,Point,Tube,apply_atom,apply_stable,pack,Candidate
from agn10_credit import acquire_zone,joint_screen

def axes(n=64,seed=12):
    r=np.random.default_rng(seed);a=r.normal(size=(n,3));a-=a.mean(0)
    u,v,c=np.linalg.qr(a)[0].T
    return r,u,c,np.sqrt(1-.35**2)*v+.35*c

def point(m=None,f=None,seed=12,slope=1.,budget=1.):
    r,u,c,d=axes(seed=seed);n=len(d);center=np.full(n,4.);base=(center+d).astype(np.float32)
    if m is None:m=np.full(n,.8)
    if f is None:f=np.eye(DIM)[0]
    def expected(y):return m+slope*(np.asarray(y,float)-base)
    return Point(u,c,d,center,1.,np.asarray(f,float),np.ones(n),r.normal(size=n),
        np.ones(n,bool),np.ones(n,bool),np.full(n,.05),budget,expected)

def atom(n=64,role=0,cell=0,risk=None):
    if risk is None:risk=np.zeros(n,bool)
    return Atom(Receiver(.4*np.eye(n)[:,cell:cell+1],np.eye(DIM)[:,role:role+1]),risk)

class Manifold(unittest.TestCase):
    def test_adaptive_releases_compensation_not_context(self):
        for seed in range(16):
            p=point(seed=seed)
            risk=np.ones(64,bool);risk[:3]=False
            closed=np.zeros(64,bool);closed[5]=True;p.opened[5]=False
            tube=Tube(p,risk);hard=Tube(p,risk,"hard")
            self.assertTrue(tube.fiber.active);self.assertFalse(hard.fiber.active)
            self.assertGreater(tube.released,50)
            d,chord=tube.choose(np.eye(64)[0]);self.assertGreater(chord,0.)
            y=p.physical(d);b=p.physical(p.direction)
            self.assertTrue(np.array_equal(y[~tube.fiber.free],b[~tube.fiber.free]))
            self.assertTrue(np.all(np.sign(tube.mean)[tube.guarded]*p.expected(y)[tube.guarded]>=tube.minimum[tube.guarded]-2e-6))
            self.assertAlmostEqual(float(np.linalg.norm(d)),1.,places=12)
            self.assertAlmostEqual(float(p.c@(d-p.direction)),0.,places=12)
    def test_guard_rejects_joint_violation_and_freezes_uncertain(self):
        m=np.full(64,.8);m[0]=.3;m[1]=.02
        p=point(m=m,slope=100.)
        risk=np.zeros(64,bool);risk[0]=risk[1]=True
        t=Tube(p,risk);self.assertFalse(t.fiber.free[1]);self.assertTrue(t.fiber.free[0])
        w=t.steer(-np.eye(64)[0]);self.assertIsNotNone(w)
        self.assertIsNone(t.check(w,t.max_chord(.45)))
        d,chord=t.choose(-np.eye(64)[0])
        self.assertEqual(p.physical(d)[1],p.physical(p.direction)[1])
    def test_metabolic_gate(self):
        p=point(budget=0.)
        new,stats=apply_atom(p,atom(),np.zeros(64,bool))
        self.assertEqual(stats["chord"],0.)
        self.assertTrue(np.array_equal(new.direction,p.direction))
    def test_response_magnitude_controls_dose(self):
        p=point(f=.01*np.eye(DIM)[0])
        q,weak=apply_atom(p,atom(),np.zeros(64,bool))
        P=point()
        _,strong=apply_atom(P,atom(),np.zeros(64,bool))
        self.assertGreater(weak["chord"],0.)
        self.assertLess(weak["chord"],strong["chord"]*.1)
    def test_matched_controls(self):
        r=np.random.default_rng(42);n=64
        g=r.uniform(2,5,n);a=r.normal(size=(n,7));b=r.normal(size=7)
        ff=r.normal(size=(n,64));contacts=r.normal(size=(7,64))
        l=r.normal(size=(n,1));v=r.normal(size=(DIM,1));l*=.4/np.linalg.norm(l@v.T)
        risk=r.random(n)<.6;at=Atom(Receiver(l,v),risk);base=Stable(n)
        maps={"base":base,**{k:Candidate(base,Atom(permute_delta(at.receiver,22),risk) if k=="shuffled" else at,k)
              for k in ("learned","shuffled","static","unlocked","hard")}}
        y,ang,ds,diag=pack(g,a,b,ff,contacts,np.ones(n),maps,np.ones(n,bool),np.ones(n,bool),np.full(n,.03),1.,
            lambda x:2+.01*np.asarray(x,float))
        self.assertGreater(diag["stats"]["chord"],0.)
        norms=[np.linalg.norm(y[k].astype(float)-y["base"]) for k in ("learned","shuffled","static","unlocked")]
        self.assertLess(max(norms)-min(norms),3e-6)
        for k in maps:self.assertAlmostEqual(ds[k],ds["base"],places=5)

class Memory(unittest.TestCase):
    def test_immutable_prior_and_roundtrip(self):
        base=Stable(64);w,ok,_=base.witness.extend([np.eye(DIM)[0]]);self.assertTrue(ok)
        first=base.append(atom(),w)
        with self.assertRaises(ValueError):first.append(atom(role=0,cell=1),w)
        w2,ok,_=w.extend([np.eye(DIM)[1]]);self.assertTrue(ok)
        second=first.append(atom(role=1,cell=1,risk=np.ones(64,bool)),w2)
        p=point();x,_=apply_stable(p,first);y,_=apply_stable(p,second)
        self.assertTrue(np.array_equal(x.direction,y.direction))
        self.assertNotEqual(base.digest(),first.digest())
        reloaded=Stable.from_state(json.loads(json.dumps(second.state())))
        self.assertEqual(second.digest(),reloaded.digest())
        z,_=apply_stable(p,reloaded);self.assertTrue(np.array_equal(z.direction,y.direction))
        self.assertEqual(first.rank,1);self.assertEqual(second.rank,2)
    def test_capacity(self):
        s=Stable(64)
        for i in range(3):s=s.append(atom(role=i),s.witness)
        with self.assertRaises(ValueError):s.append(atom(role=3),s.witness)

def cohort():
    pairs=[]
    for phase in (1,2):
        for ctx in (0,1):
            rec=[]
            for role in (0,1):
                m=np.full(64,-.2);m[0]=(.025 if role==0 else -.025) if phase==1 else (-.008 if role==0 else -.015)
                m[2]=.04 if ctx else -.04
                f=np.zeros(DIM);f[0]=.7*(1 if role==0 else -1);f[1]=.4*ctx
                p=point(m,f)
                rec.append(dict(point=p,margin=m,spikes=m>0,slope=np.ones(64),feature=f,chemistry=.5,realized=p.expected))
            pairs.append(dict(phase=phase,zones={0:tuple(rec)}))
    return pairs

class Credit(unittest.TestCase):
    def test_cross_phase_credit_and_proxy(self):
        rows=cohort();s=Stable(64);a,r=acquire_zone(rows,0,s)
        self.assertGreater(r["eligible_slots"],0);self.assertGreater(a.receiver.norm,0.)
        self.assertTrue(a.risk[2]);self.assertFalse(a.risk[0])
        self.assertLess(np.linalg.norm(a.receiver.respond(np.eye(DIM)[1])),1e-10)
        # A known compatible FIT-only candidate with actual relative credit.
        v=joint_screen(rows,[s],[a])
        self.assertGreater(v["new_role_bits"],0)
        self.assertEqual(v["context_lost"],0)
        self.assertGreater(v["active_endpoints"],0)
    def test_no_evidence_abstains(self):
        rows=cohort();s=Stable(64);a,r=acquire_zone(rows[:2],0,s)
        self.assertEqual(a.receiver.rank,0)
        self.assertFalse(joint_screen(rows,[s],[a])["passed"])

if __name__=="__main__":unittest.main()
