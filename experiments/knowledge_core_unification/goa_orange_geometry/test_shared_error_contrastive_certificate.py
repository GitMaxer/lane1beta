import unittest
import numpy as np
from .shared_error_contrastive_certificate import *
from .local_contrastive_revision import make_inventory,global_score
class TestPairCert(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.x=r.normal(size=(24,D));self.y=r.normal(size=(24,D));self.inv=make_inventory(self.x,self.y,np.repeat(np.arange(4),6),np.array(list('ABCDEF')*4),np.arange(24),np.ones(24,bool),42);self.t=np.r_[r.normal(size=D*D),r.random(D)]
    def test_all(self):
        exact=global_score(self.inv,self.t)
        for bits in (4,8):
            for layout in ('block','column'):
                for mode in ('block','row','column','both'):
                    m=build(self.t,layout,bits,mode)
                    for k in (1,3):
                        s,o,ok,lb,c,b=certificate(self.inv,m,k);true=np.argsort(exact,axis=1)[:,:k]
                        self.assertTrue(np.all(np.sort(o[ok],axis=1)==np.sort(true[ok],axis=1)))
    def test_mixed(self):
        m=build(self.t,'column',('mixed',4),'column',importance(self.t,self.x,self.y))
        self.assertEqual(m.bits.count(8),5);self.assertEqual(m.bits.count(4),8);self.assertGreater(m.numeric_bytes,0)
    def test_ties(self):
        m=build(np.zeros_like(self.t),'block',8,'column')
        for k in (1,3):self.assertFalse(certificate(self.inv,m,k)[2].any())
    def test_bounds(self):
        m=build(self.t,'block',8,'both');s,o,ok,lb,*_=certificate(self.inv,m,3)
        E=global_score(self.inv,self.t)
        for i in range(len(o)):
            outside=np.setdiff1d(np.arange(E.shape[1]),o[i]);d=E[i,outside].min()-E[i,o[i]].max()
            self.assertLessEqual(lb[i],d)
    def test_range(self):
        m=build(self.t*1e8,'block',8,'block')
        with self.assertRaises(ValueError):certificate(self.inv,m,1)
    def test_consistent(self):
        # Shared error bound can certify small score differences despite large common offsets.
        x=np.ones((12,D)); y=np.tile(np.linspace(0,1,6),2)[:,None]*np.ones((1,D))+10.
        inv=make_inventory(x,y,np.repeat(np.arange(2),6),np.array(list('ABCDEF')*2),np.arange(12),np.ones(12,bool),1)
        t=np.r_[np.eye(D).ravel(),np.ones(D)];m=build(t,'block',8,'column')
        self.assertTrue(certificate(inv,m,1)[2].all())
    def test_scale_stress(self):
        for power in (-200,-50,-15,-5,0,3,5):
            inv=make_inventory(self.x*10.**power,self.y*10.**power,self.inv.actor,self.inv.act,np.arange(len(self.x)),np.ones(len(self.x),bool),42)
            t=self.t*10.**min(power,5);E=global_score(inv,t)
            m=build(t,'block',8,'both');s,o,ok,lb,*_=certificate(inv,m,3)
            for i in range(len(o)):
                outside=np.setdiff1d(np.arange(E.shape[1]),o[i]);d=E[i,outside].min()-E[i,o[i]].max()
                self.assertLessEqual(lb[i],d)
    def test_owned_payload(self):
        m=build(self.t,'block',8,'column');a=m.coefficients()
        self.t[:]=0.
        self.assertTrue(np.array_equal(a,m.coefficients()))
        with self.assertRaises(ValueError):m.packed[0][0][0]=0
        with self.assertRaises(ValueError):m.radii[0][0]=0
