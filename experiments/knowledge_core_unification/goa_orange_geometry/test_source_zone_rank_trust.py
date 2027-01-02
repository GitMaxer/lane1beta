import unittest
import numpy as np
from .source_zone_rank_trust import *
from .local_contrastive_revision import make_inventory,winners
class TestZoneTrust(unittest.TestCase):
    def setUp(self):
        from ..goa_orange_integration import rank_trust_path
        self.trust=rank_trust_path
        r=np.random.default_rng(42);x=r.normal(size=(24,12));y=r.normal(size=(24,12));self.v=make_inventory(x,y,np.repeat(np.arange(4),6),np.array(list('ABCDEF')*4),np.arange(24),np.ones(24,bool),42)
        self.s=r.normal(size=self.v.mask.shape);self.d=r.normal(size=self.s.shape);self.old=np.isin(self.v.act,list('ABC'));self.new=~self.old
    def test_outside(self):
        v=np.tile([0,1,-1,2,1,-1],4);a=np.array([.5,0.,.1]);s=apply_caps(self.s,self.d,v,a)
        self.assertEqual(s[v<0].tobytes(),self.s[v<0].tobytes())
        self.assertEqual(s[v==1].tobytes(),self.s[v==1].tobytes())
    def test_caps(self):
        v=np.tile([0,1,2,0,1,2],4);a,r=fit_caps(self.v,self.s,self.d,v,self.old,self.new,self.trust)
        q=apply_caps(self.s,self.d,v,a);self.assertTrue(np.array_equal(winners(self.v,q)[self.old],winners(self.v,self.s)[self.old]))
        self.assertTrue(all(x['old_groups']==4 and x['new_groups']==4 for x in r))
    def test_insufficient_groups(self):
        v=np.full(24,-1);v[:6]=0
        a,r=fit_caps(self.v,self.s,self.d,v,self.old,self.new,self.trust);self.assertTrue(np.array_equal(a,np.zeros(3)));self.assertTrue(all(x['status']=='insufficient_independent_groups'for x in r))
    def test_conflicting(self):
        v=np.tile([0,1,2,0,1,2],4);s=np.zeros_like(self.s)
        a,r=fit_caps(self.v,s,self.d,v,self.old,self.new,self.trust);self.assertTrue(np.array_equal(a,np.zeros(3)))
    def test_gate_source_only(self):
        a=self.v.x[:12];b=self.v.x[12:15];th,o=fit_gate(self.v.x,a,b,self.v.actor,self.new)
        z=assign(self.v.x,a,b,th);self.assertTrue(np.all(np.isin(z,[-1,0,1,2])))
        if th>=0:self.assertLessEqual(next(x['old']for x in o if x['threshold']==th),.35)
    def test_invalid(self):
        with self.assertRaises(ValueError):apply_caps(self.s,self.d,np.full(24,7),[1.])
        with self.assertRaises(ValueError):fit_caps(self.v,self.s,self.d,np.zeros(24,int),self.old,self.old,self.trust)
