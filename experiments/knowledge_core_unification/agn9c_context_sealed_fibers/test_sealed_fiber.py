import unittest
import numpy as np
from sealed_fiber import Fiber,FiberMap,pack,TURNS
from sealed_contrast_credit import acquire_zone
from receptor import Receiver,DIM
from geometry import centered,unit

def axes(n,seed):
    rng=np.random.default_rng(seed)
    q,_=np.linalg.qr(centered_matrix(rng.normal(size=(n,3))))
    u,r,c=q.T;d=np.sqrt(.84)*r+.4*c
    return rng,u,r,c,d

def centered_matrix(x):return x-x.mean(0)

def fixture(n=64,seed=8):
    r=np.random.default_rng(seed)
    g=r.uniform(2,5,n);a=r.normal(size=(n,7));b=r.normal(size=7)
    ff=r.normal(size=(n,64));contacts=r.normal(size=(7,64))
    weights=r.uniform(.2,1,n);opened=r.random(n)>.2;seal=r.random(n)<.2
    l=r.normal(size=(n,2));v=r.normal(size=(DIM,2));l*=.2/np.linalg.norm(l@v.T)
    d=Receiver(l,v)
    maps=dict(base=Receiver.zero(n),learned=FiberMap(d,seal),
        shuffled=FiberMap(Receiver(l[r.permutation(n)],v),seal,"shuffled"),
        static=FiberMap(d,seal,"static"),unlocked=FiberMap(d,seal,"unlocked"))
    return g,a,b,ff,contacts,weights,maps,opened

class Geometry(unittest.TestCase):
    def test_exact_fiber_and_old_leak(self):
        for n in (64,128):
            for seed in range(16):
                rng,u,r,c,d=axes(n,seed);free=rng.random(n)>.35
                b=Fiber(d,u,c,free);w=b.steer(rng.normal(size=n))
                self.assertTrue(b.active);self.assertIsNotNone(w)
                chord=2*b.radius*np.sin(.45/2)
                y=b.rotate(w,chord)
                self.assertTrue(np.array_equal(y[~free],d[~free]))
                self.assertAlmostEqual(np.linalg.norm(y),1.,places=12)
                self.assertAlmostEqual(float(y@u),float(d@u),places=12)
                self.assertAlmostEqual(float(y@c),float(d@c),places=12)
                self.assertAlmostEqual(float(y.sum()),float(d.sum()),places=12)
                self.assertAlmostEqual(np.linalg.norm(y-d),chord,places=12)
                old=unit(d+.2*w)
                self.assertGreater(np.linalg.norm(old[~free]-d[~free]),1e-6)
                lo,hi=b.bounds()
                self.assertTrue(np.all(y-d>=lo-1e-12) and np.all(y-d<=hi+1e-12))
    def test_matched_physical_chord(self):
        for seed in range(8):
            args=fixture(seed=seed)
            g,*_,maps,opened=args
            y,angle,d,diag=pack(*args)
            self.assertTrue(diag["fiber"]["active"])
            self.assertGreater(angle,0)
            for k in ("learned","static","shuffled"):
                lock=~opened|maps[k].sealed
                self.assertTrue(np.array_equal(y[k][lock],y["base"][lock]))
                self.assertAlmostEqual(d[k],d["base"],places=5)
            doses=[np.linalg.norm(y[k].astype(float)-y["base"]) for k in maps if k!="base"]
            self.assertLess(max(doses)-min(doses),3e-6)
    def test_no_support_no_perturbation(self):
        args=list(fixture());args[-1]=np.zeros(64,bool)
        ys,_,_,diag=pack(*args)
        self.assertFalse(diag["fiber"]["active"])
        self.assertTrue(all(np.array_equal(y,ys["base"]) for y in ys.values()))
    def test_full_lock_and_rank_zero(self):
        args=list(fixture());maps=args[-2]
        for k in maps:
            if k!="base":maps[k]=FiberMap(maps[k].receiver,np.ones(64,bool),maps[k].mode)
        ys,_,_,diag=pack(*args)
        self.assertFalse(diag["fiber"]["active"])
        for k in maps:
            if k!="base":maps[k]=FiberMap(Receiver.zero(64),maps[k].sealed,maps[k].mode)
        ys,_,_,diag=pack(*args)
        self.assertEqual(diag["fiber"]["reason"],"zero_rank")

def cohort():
    # Controlled synthetic receipt, not a native result. Context flips cell 2
    # only. Role at cell 0 is observed in phase 1; in phase 2 a relative
    # margin survives but no spike contrast. Orthogonal field e1 is context.
    n=64;rng,u,r,c,d=axes(n,12);Q=np.stack([u,r,c],axis=1)
    pairs=[]
    for phase in (1,2):
        for ctx in (0,1):
            recs=[]
            for role in (0,1):
                m=np.full(n,-.2);m[0]=(.025 if role==0 else -.025) if phase==1 else (-.008 if role==0 else -.015)
                m[2]=.04 if ctx else -.04
                f=np.zeros(DIM);f[0]=(.7 if role==0 else -.7);f[1]=.4*ctx
                base=np.full(n,4.);coef=1.;center=base+d
                def pred(y,center=center,m=m):return m+(y-center)
                recs.append(dict(margin=m,spikes=m>0,open=np.ones(n,bool),
                    slope=np.ones(n),basis=Q,feature=f,chemistry=.5,sd=np.full(n,.05),
                    inv=dict(direction=d,base=base,coef=coef,state_weight=np.ones(n),predict=pred,cert=np.ones(n,bool))))
            pairs.append(dict(phase=phase,zones={0:tuple(recs)}))
    return pairs

class Credit(unittest.TestCase):
    def test_role_credit_and_context_null(self):
        d,seal,stats=acquire_zone(cohort(),0,64)
        self.assertTrue(seal[2]);self.assertFalse(seal[0])
        self.assertGreater(stats["eligible_slots"],0);self.assertGreater(d.norm,0)
        f=np.zeros(DIM);f[1]=1.
        self.assertLess(np.linalg.norm(d.respond(f)),1e-10)
    def test_no_cross_phase_or_context_conflict(self):
        p=cohort();d,_,s=acquire_zone(p[:2],0,64);self.assertEqual(d.norm,0.)
        # If context confounds that same role cell, seal it globally.
        p=cohort()
        p[1]["zones"][0][0]["spikes"][0]=False
        d,seal,s=acquire_zone(p,0,64)
        self.assertTrue(seal[0]);self.assertEqual(d.norm,0.)
    def test_unreachable_and_chemical_off(self):
        p=cohort()
        for row in p:
            for rec in row["zones"][0]:
                rec["inv"]["predict"]=lambda y:np.full(64,-.3)
        d,_,s=acquire_zone(p,0,64);self.assertEqual(d.norm,0.)
        p=cohort()
        for row in p:
            for rec in row["zones"][0]:rec["chemistry"]=0.
        d,_,s=acquire_zone(p,0,64);self.assertEqual(d.norm,0.)

if __name__=="__main__":unittest.main()
