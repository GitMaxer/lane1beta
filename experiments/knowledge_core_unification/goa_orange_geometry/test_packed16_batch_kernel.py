import unittest
import numpy as np
from .packed16_batch_kernel import *
from .progressive_model_precision import gap
from .local_contrastive_revision import make_inventory,global_score,Inventory
class TestPackedBatch(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.x=r.normal(size=(24,D));self.y=r.normal(size=(24,D));self.inv=make_inventory(self.x,self.y,np.repeat(np.arange(4),6),np.array(list('ABCDEF')*4),np.arange(24),np.ones(24,bool),42);self.t=np.r_[r.normal(size=D*D),r.random(D)]
    def test_batch_parity(self):
        E=global_score(self.inv,self.t);prep=prepare_groups(self.inv)
        for layout in ('block','column'):
            p=encode(self.t,layout);a,r=p.decode(np.full(D+1,16));arch=from_planes(p)
            self.assertEqual(p.bytes,arch.bytes);self.assertEqual(arch.codes.dtype,np.dtype('<i2'))
            for k in (1,3):
                for f in (lambda:padded(self.inv,arch,k),lambda:grouped(prep,arch,k)):
                    s,o,ok,l=f();truth=np.argsort(E,axis=1)[:,:k]
                    self.assertTrue(np.all(np.sort(o[ok],axis=1)==np.sort(truth[ok],axis=1)))
                    for i in range(len(s)):
                        q,b,c,d,_=gap(self.inv.x[i],self.inv.y[i],a,r,p.max_ref,k)
                        self.assertTrue(np.allclose(q,s[i],rtol=0,atol=1e-12));self.assertEqual(ok[i],c)
                        outside=np.setdiff1d(np.arange(E.shape[1]),o[i]);self.assertLessEqual(l[i],np.min(E[i,outside])-np.max(E[i,o[i]]))
    def test_group_reject(self):
        v=self.inv;y=v.y.copy();y[1,0,0]+=1.
        q=Inventory(v.x,y,v.mask,v.t,v.actor,v.act,v.ids,v.candidate_ids)
        with self.assertRaises(ValueError):prepare_groups(q)
    def test_ties(self):
        p=from_theta(np.zeros_like(self.t),'block');q=prepare_groups(self.inv)
        for k in (1,3):
            self.assertFalse(padded(self.inv,p,k)[2].any());self.assertFalse(grouped(q,p,k)[2].any())
    def test_owned(self):
        p=from_theta(self.t,'block')
        with self.assertRaises(ValueError):p.codes[0,0]=0
        with self.assertRaises(ValueError):p.scales[0]=0
    def test_group_score(self):
        p=prepare_groups(self.inv)
        self.assertTrue(np.allclose(grouped_exact(p,self.t),global_score(self.inv,self.t),rtol=0,atol=1e-12))
        self.assertGreater(p.prepared_numeric_bytes,0);self.assertGreater(p.membership_bytes,0)
    def test_uneven(self):
        g=np.r_[np.repeat(0,6),np.repeat(1,8),np.repeat(2,10)]
        v=make_inventory(self.x,self.y,g,self.inv.act,np.arange(24),np.ones(24,bool),42);p=from_theta(self.t,'column')
        for k in (1,3):
            a=padded(v,p,k);b=grouped(prepare_groups(v),p,k)
            self.assertTrue(np.allclose(a[0][v.mask],b[0][v.mask],rtol=0,atol=1e-12))
            self.assertTrue(np.array_equal(a[2],b[2]))
    def test_scale_stress(self):
        for power in (-200,-50,-15,-5,0,3,5):
            v=make_inventory(self.x*10.**power,self.y*10.**power,self.inv.actor,self.inv.act,np.arange(24),np.ones(24,bool),42)
            t=self.t*10.**min(power,5);E=global_score(v,t);p=from_theta(t,'column')
            for s,o,ok,l in (padded(v,p,3),grouped(prepare_groups(v),p,3)):
                outside=v.mask.copy();outside[np.arange(len(s))[:,None],o]=False
                d=np.min(np.where(outside,E,np.inf),axis=1)-np.max(E[np.arange(len(s))[:,None],o],axis=1)
                self.assertTrue(np.all(l<=d))
    def test_invalid_archive(self):
        p=from_theta(self.t,'block');q=p.codes.astype(np.int64);q[0,0]=65536
        with self.assertRaises(ValueError):Packed16(q,p.scales,p.layout,p.max_ref)
        with self.assertRaises(ValueError):Packed16(p.codes.astype(float),p.scales,p.layout,p.max_ref)
