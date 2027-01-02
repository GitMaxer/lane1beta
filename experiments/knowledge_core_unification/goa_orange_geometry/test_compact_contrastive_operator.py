import unittest
import numpy as np
from .compact_contrastive_operator import *
from .local_contrastive_revision import make_inventory,global_score
class TestCompact(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.x=r.normal(size=(24,D));self.y=r.normal(size=(24,D));self.inv=make_inventory(self.x,self.y,np.repeat(np.arange(4),6),np.array(list('ABCDEF')*4),np.arange(24),np.ones(24,bool),42);self.t=np.r_[r.normal(size=D*D),r.random(D)]
    def test_packed(self):
        for bits in (4,8):
            p=quantize(np.array([-3.,0.,1.]),bits)
            self.assertEqual(len(p[0]),2 if bits==4 else 3)
            self.assertEqual(len(decode(p,bits)),3)
            self.assertEqual(decode(p,bits)[1],0)
    def test_certificates(self):
        exact=global_score(self.inv,self.t);tw=np.argmin(exact,axis=1)
        for bits in (4,8):
            _,a,r,n=compress(self.t,bits);s,lo,hi,w,ok=certified(self.inv,a,r,max(abs(self.t)))
            self.assertTrue(np.all(lo<=exact));self.assertTrue(np.all(hi>=exact));self.assertTrue(np.array_equal(w[ok],tw[ok]))
            self.assertLess(n,self.t.nbytes)
    def test_ties(self):
        _,a,r,_=compress(np.zeros_like(self.t),8)
        s,lo,hi,w,ok=certified(self.inv,a,r,0.)
        self.assertFalse(ok.any())
    def test_factor_parity(self):
        for r in (1,2,4,8,12):
            q=truncate(self.t,r)
            self.assertTrue(np.allclose(rank_score(self.inv,q,r),global_score(self.inv,expand(q,r)),rtol=0,atol=1e-12))
        self.assertTrue(np.allclose(expand(truncate(self.t,12),12),self.t,atol=1e-12))
    def test_failure(self):
        with self.assertRaises(ValueError):certified(self.inv,self.t,[-1.,0.],1.)
        with self.assertRaises(ValueError):quantize([1.,np.nan],8)
        with self.assertRaises(ValueError):certified(self.inv,self.t,[0.,0.],1e8)
    def test_underflow(self):
        t=np.full_like(self.t,1e-320)
        _,a,r,_=compress(t,8)
        _,lo,hi,_,_=certified(self.inv,a,r,max(abs(t)))
        s=global_score(self.inv,t)
        self.assertTrue(np.all(lo<=s));self.assertTrue(np.all(hi>=s))
    def test_training(self):
        r=2;q=truncate(self.t,r);coef,rec=fit_rank(self.inv,q,np.full(24,1/24),r,.1)
        self.assertTrue(np.isfinite(coef).all());self.assertEqual(coef.shape,((2*r+1)*D,))
    def test_scale_stress(self):
        r=np.random.default_rng(411)
        for exponent in (-200,-50,-15,-5,0,3,5):
            x=self.x*10.**exponent; y=self.y*10.**exponent
            v=make_inventory(x,y,self.inv.actor,self.inv.act,np.arange(len(x)),np.ones(len(x),bool),42)
            t=self.t*10.**min(exponent,5)
            exact=global_score(v,t)
            _,a,h,_=compress(t,8)
            _,lo,hi,w,ok=certified(v,a,h,max(abs(t)))
            self.assertTrue(np.all(lo<=exact));self.assertTrue(np.all(hi>=exact))
            self.assertTrue(np.array_equal(w[ok],np.argmin(exact,axis=1)[ok]))
