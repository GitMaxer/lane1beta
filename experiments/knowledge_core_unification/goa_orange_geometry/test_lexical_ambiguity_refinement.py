import unittest
import numpy as np
from .lexical_ambiguity_refinement import *
from .lexical_directed_contrastive import LexList,sham
class TestAmbiguity(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);q=r.normal(size=(8,DIM));y=r.normal(size=(8,5,DIM));mask=np.ones((8,5),bool);p=np.zeros_like(mask);p[:,:2]=True
        self.v=LexList(q,y,mask,p,np.repeat([1,2],4),np.arange(8),np.tile(np.arange(5),(8,1)),np.ones(8,bool))
        self.base=r.normal(size=mask.shape); self.delta=r.normal(size=mask.shape)
    def test_outside(self):
        th=np.median(margin(self.base,self.v.mask));s,g=gate_score(self.base,self.delta,self.v.mask,th,.5)
        self.assertEqual(self.base[~g].tobytes(),s[~g].tobytes());self.assertEqual(g.sum(),4)
    def test_zero(self):
        s,g=gate_score(self.base,self.delta,self.v.mask,1e9,0.)
        self.assertFalse(g.any());self.assertEqual(s.tobytes(),self.base.tobytes())
    def test_acceptance(self):
        s=np.tile([0.,.5,1.,2.,3.],(8,1));r=acceptance(s,self.v,.1)
        self.assertEqual(r['correct'],8);self.assertEqual(r['false_accept'],0)
        s[:,2]=-1.;r=acceptance(s,self.v,.1);self.assertEqual(r['false_accept'],8)
    def test_tie(self):
        s=np.zeros_like(self.base);r=acceptance(s,self.v,0.);self.assertEqual(r['accepted'],0)
    def test_features(self):
        H=directed_features(self.v);self.assertEqual(H.shape,(8,5,128));t,r=fit_residual(self.v,self.base,H,self.v.pos,.1,maxiter=20)
        self.assertTrue(np.isfinite(t).all())
    def test_refuse_acceptance_small(self):
        s=np.tile([0.,.5,1.,2.,3.],(8,1));th,_=fit_acceptance(s,self.v);self.assertIsNone(th)
    def test_lexical_no_positive_dependency(self):
        from .benchmark_lexical_relation_geometry import Node,lexical
        from .lexical_directed_contrastive import fit_space,sparse_doc
        ns={i:Node(i,4,(f'w{i}',),f'unique word {i}')for i in range(8)}
        sp=fit_space(list(ns.values()));raw={i:lexical(v)for i,v in ns.items()};sd={i:sparse_doc(v,sp)for i,v in ns.items()}
        c=np.zeros_like(self.base);a=lexical_features(self.v,ns,raw,sd,sp,c,c,c)
        v=LexList(self.v.q,self.v.y,self.v.mask,sham(self.v,1),self.v.groups,self.v.source,self.v.candidate,self.v.no_phrase)
        b=lexical_features(v,ns,raw,sd,sp,c,c,c)
        self.assertEqual(a.shape,(8,5,128));self.assertTrue(np.isfinite(a).all());self.assertTrue(np.array_equal(a,b))
    def test_bad_threshold(self):
        with self.assertRaises(ValueError):gate_score(self.base,self.delta,self.v.mask,float('nan'),.5)
