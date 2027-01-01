import sys,unittest
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parent.parent/'blue_causal_temporal_math')]
import numpy as np
from conserved import Conserved,Lane,encode,METHODS
from causal_mixer import ClockScope,block_walsh4,role_codes
class Tests(unittest.TestCase):
    def setUp(self):
        self.s=ClockScope('o','s',0,10,8,2);self.a=np.ones((2,64));self.l=[Lane('s','r','direct',2,1.,1.),Lane('s','source','fallback',-1,1.,1.)]
    def call(self,m,**kw):
        d=dict(owner='o',source='s',revision=0,tick=11,frame=self.a,lanes=self.l);d.update(kw);return m.add(**d)
    def test_missing(self):
        for lanes in ([None,None],[Lane('s','source','fallback',0,1.,1.),self.l[1]],[Lane('x','r','direct',1,1.,1.),self.l[1]], [Lane('s','absent','absent',-1,0.,0.),self.l[1]]):
            with self.assertRaises(ValueError):self.call(Conserved(self.s),lanes=lanes)
    def test_clock(self):
        m=Conserved(self.s);self.call(m)
        with self.assertRaises(ValueError):self.call(m)
        with self.assertRaises(ValueError):m.finish()
        for t in range(12,19):self.call(m,tick=t)
        self.assertEqual(m.finish().shape,(64,))
        with self.assertRaises(ValueError):m.finish()
    def test_homogeneous_and_norm(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(8,2,64));r=rng.integers(-1,6,(8,2))
        for m in METHODS:self.assertTrue(np.allclose(encode(x*.5,r,m),encode(x,r,m)*.5,atol=1e-14))
        self.assertAlmostEqual(np.linalg.norm(encode(x,r,'hybrid')),np.linalg.norm(encode(x,r,'permuted_norm')),places=14)
    def test_zero_cycle_clock(self):
        x=np.zeros((8,2,64));x[:4,0,0]=.5;x[4:,0,0]=[-1,-1,1,1];y=x.copy();y[4:]=y[4:][::-1];r=np.zeros(x.shape[:2],dtype=int)
        self.assertEqual(np.linalg.norm(encode(x,r,'cycle_only')[32:48]),0)
        self.assertGreater(np.linalg.norm(encode(x,r)[32:48]-encode(y,r)[32:48]),0)
        for method in ('selector','robust_selector','soft_selector'):
            self.assertTrue(np.array_equal(encode(x,r,method)[32:48],encode(x,r,'clock_only')[32:48]))
            self.assertTrue(np.array_equal(encode(y,r,method)[32:48],encode(y,r,'clock_only')[32:48]))
    def test_batch_reference(self):
        rng=np.random.default_rng(73);x=rng.normal(size=(16,2,64));r=rng.integers(-1,6,(16,2));T,Z=x.shape[:2];z=block_walsh4(x).reshape(T,Z,4,16);q=z.sum(1);t=(2*np.arange(T)+1)/T-1
        dc=q[:,0].sum(0);ema=np.sum(q[:,1]*.72**np.arange(T-1,-1,-1)[:,None],axis=0);role=(z[:,:,3]*role_codes(719)[r.clip(0)]*(r>=0)[:,:,None]*(1+.5*t)[:,None,None]).sum((0,1));late=q[T//2:,2];nxt=np.roll(late,-1,axis=0);w=late.max(0)-late.min(0);cycle=np.divide((late*nxt*(nxt-late)).sum(0),w*w,out=np.zeros(16),where=w>1e-12);clock=(q[:,2]*t[:,None]).sum(0);ref=np.concatenate([dc,ema,cycle+.5*clock,role])/(T*Z)
        self.assertTrue(np.allclose(ref,encode(x,r),atol=1e-14,rtol=0.))
        ref2=np.concatenate([dc+.5*ema,clock,cycle,role])/(T*Z)
        self.assertTrue(np.allclose(ref2,encode(x,r,'orthogonal_split'),atol=1e-14,rtol=0.))
        self.assertAlmostEqual(np.linalg.norm(ref2),np.linalg.norm(encode(x,r,'orthogonal_permuted')),places=14)
    def test_fallback_neutral(self):
        x=np.ones((8,2,64));r=np.full((8,2),-1,dtype=int);self.assertEqual(np.linalg.norm(encode(x,r)[48:]),0.)
    def test_same_tick_no_serial_order(self):
        x=np.random.default_rng(1).normal(size=(8,2,64));r=np.random.default_rng(2).integers(-1,6,(8,2));self.assertTrue(np.array_equal(encode(x,r),encode(x[:,::-1],r[:,::-1])))
if __name__=='__main__':unittest.main()
