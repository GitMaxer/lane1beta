import unittest
import numpy as np
from .contextual_relation_orientation import *
class TestContextual(unittest.TestCase):
    def setUp(self):
        self.r=RelationRow(1,('the',),('cat',),('in',),('box',),('sat',),'Content-Container(e1,e2)')
    def test_swap(self):
        r=self.r.swapped();self.assertEqual(r.surface,self.r.surface);self.assertEqual(r.label,'Content-Container(e2,e1)');self.assertEqual(r.swapped(),self.r)
        a=dense(self.r,'geometry');b=dense(r,'geometry');self.assertTrue(np.allclose(a[:D],b[:D]));self.assertTrue(np.allclose(a[D:],-b[D:]))
    def test_roles(self):
        self.assertNotEqual(role_features(self.r),role_features(self.r.swapped()))
        self.assertEqual(role_features(self.r,False),role_features(self.r.swapped(),False))
        for mode in ('geometry','flat','rolehash'):self.assertEqual(dense(self.r,mode).shape,(256,))
    def test_gated(self):
        s=np.array([[0.,2.],[1.,1.1]]);d=np.ones_like(s);q,g=gated(s,d,.5,.5)
        self.assertEqual(s[~g].tobytes(),q[~g].tobytes());self.assertEqual(g.sum(),1)
    def test_shuffle(self):
        y=np.array([0,0,1,1,2,2,2,3]);p=permute_labels(y,1)
        self.assertFalse(np.any(y==p));self.assertTrue(np.array_equal(np.sort(y),np.sort(p)))
    def test_conformal(self):
        s=np.tile([0.,2.],(20,1));y=np.ones(20,int);g=np.arange(20);q=conformal_fit(s,y,g)
        self.assertEqual(q['rank'],19);r=conformal_eval(s,y,g,q['threshold'])
        self.assertEqual(r['covered'],20);self.assertEqual(r['singleton_correct'],20)
    def test_fit(self):
        r=np.random.default_rng(42);X=r.normal(size=(20,256));B=np.zeros((20,3));y=np.tile([0,1],10);g=np.arange(20)
        t,info=fit_logit(X,B,y,g,.1,3,maxiter=20);self.assertEqual(residual(X,t,3).shape,(20,3))
    def test_parse(self):
        d=b'1\t"The <e1>cat</e1> in a <e2>box</e2>."\nContent-Container(e1,e2)\nComment: none\n\n'
        r=parse(d)[0];self.assertEqual(r.e1,('cat',));self.assertEqual(r.e2,('box',))
    def test_partition(self):
        r=[RelationRow(i,('a',),('x'+str(i),),('of',),('y'+str(i),),('b',),'Other')for i in range(20)]
        t=[r[0],RelationRow(99,('a',),('never',),('of',),('seen',),('b',),'Other')]
        a,b,c,d,e=partition(r,t,42);self.assertEqual(len(e),1)
        p=[set(q.pair for q in v)for v in (a,b,c,d,e)]
        self.assertTrue(all(not p[i]&p[j]for i in range(len(p))for j in range(i)))
    def test_conformal_group_max(self):
        s=np.tile([0.,2.],(20,1));y=np.ones(20,int);y[0]=0;g=np.repeat(np.arange(10),2)
        q=conformal_fit(s,y,g,.9);self.assertEqual(q['rank'],10)
        self.assertGreater(q['threshold'],.8)
    def test_invalid_gate(self):
        s=np.zeros((2,2))
        with self.assertRaises(ValueError):gated(s,s,float('nan'),.5)
    def test_absent_sparse_class(self):
        from .benchmark_contextual_relation_orientation import SparseBank
        class Dummy:
            classes_=np.array([0,2])
            def decision_function(self,X):return np.tile([1.,2.],(len(X),1))
        b=SparseBank.__new__(SparseBank);b.model=Dummy();s=b.score(np.zeros((3,4)),3)
        self.assertTrue(np.all(s[:,1]==-1e6));self.assertTrue(np.all(np.argmax(s,axis=1)==2))
    def test_absent_dense_class(self):
        r=np.random.default_rng(42);X=r.normal(size=(8,256));B=np.zeros((8,3));B[:,1]=-1e6;y=np.tile([0,2],4)
        t,_=fit_logit(X,B,y,np.arange(8),.1,3,maxiter=20);s=B+residual(X,t,3)
        self.assertFalse(np.any(np.argmax(s,axis=1)==1));self.assertTrue(np.isfinite(s).all())
