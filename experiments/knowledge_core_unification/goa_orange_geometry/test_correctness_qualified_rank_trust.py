import unittest
import numpy as np
from .correctness_qualified_rank_trust import *
from .source_zone_rank_trust import apply_caps
from .local_contrastive_revision import make_inventory
class TestQualified(unittest.TestCase):
    def setUp(self):
        from ..goa_orange_integration import rank_trust_path
        self.trust=rank_trust_path
        r=np.random.default_rng(42);x=r.normal(size=(24,12));y=r.normal(size=(24,12));self.v=make_inventory(x,y,np.repeat(np.arange(4),6),np.array(list('ABCDEF')*4),np.arange(24),np.ones(24,bool),42)
        self.s=np.ones(self.v.mask.shape);self.s[np.arange(24),self.v.t]=0.;self.d=r.normal(size=self.s.shape);self.old=np.isin(self.v.act,list('ABC'));self.new=~self.old
    def test_strict_correct(self):
        q=qualified_old(self.v,self.s,self.old)
        self.assertTrue(np.array_equal(q,self.old))
        i=np.flatnonzero(self.old)[0];j=(self.v.t[i]+1)%self.s.shape[1];self.s[i,j]=0.
        q=qualified_old(self.v,self.s,self.old);self.assertFalse(q[i]);self.assertEqual(q.sum(),self.old.sum()-1)
    def test_wrong_not_protected(self):
        i=np.flatnonzero(self.old)[0];self.s[i,self.v.t[i]]=3.
        q=qualified_old(self.v,self.s,self.old);self.assertFalse(q[i])
        a=self.s.copy();a[i,self.v.t[i]]=-1.
        r=retention(self.v,self.s,a,self.old);self.assertEqual(r['corrected'],1);self.assertEqual(r['lost'],0)
    def test_lost(self):
        i=np.flatnonzero(self.old)[0];a=self.s.copy();a[i,self.v.t[i]]=3.
        r=retention(self.v,self.s,a,self.old);self.assertEqual(r['lost'],1);self.assertEqual(r['retained'],self.old.sum()-1)
    def test_exact_cap(self):
        z=np.tile([0,1,2,0,1,2],4);a,p=fit_qualified(self.v,self.s,self.d,z,self.old,self.new,self.trust)
        q=apply_caps(self.s,self.d,z,a);r=retention(self.v,self.s,q,self.old);self.assertEqual(r['lost'],0)
    def test_insufficient_groups(self):
        s=self.s.copy();s[self.old]=0.
        a,p=fit_qualified(self.v,s,self.d,np.zeros(24,int),self.old,self.new,self.trust,1)
        self.assertEqual(a[0],0.);self.assertEqual(p[0]['status'],'insufficient_independent_groups')
    def test_no_correct(self):
        s=np.zeros_like(self.s);r=retention(self.v,s,self.s,self.old)
        self.assertIsNone(r['retained_fraction']);self.assertEqual(r['corrected'],self.old.sum())
