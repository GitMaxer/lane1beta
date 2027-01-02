import unittest
import numpy as np
from .typed_inverse_role_action import *
class TestTypedAction(unittest.TestCase):
    def setUp(self):
        self.labels=['Content-Container(e1,e2)','Content-Container(e2,e1)','Other'];self.p=inverse_permutation(self.labels);r=np.random.default_rng(42);self.X=r.normal(size=(8,256));_,_,n=schema(self.p);self.t=r.normal(size=n)
    def test_involution(self):
        self.assertTrue(np.array_equal(self.p[self.p],np.arange(3)));self.assertEqual(self.p[-1],2)
    def test_tied(self):
        a=tied_logits(self.X,self.t,self.p);x=self.X.copy();x[:,D:]*=-1;b=tied_logits(x,self.t,self.p)
        self.assertTrue(np.array_equal(a,b[:,self.p]))
    def test_action_pair(self):
        r=np.random.default_rng(1);a=r.normal(size=(8,3));b=r.normal(size=(8,3));m=np.array([True,False,True])
        for mode in ('canonical','symmetrize'):
            z,q=typed_pair(a,b,self.p,m,mode)
            self.assertTrue(np.array_equal(q[:,self.p],z));self.assertTrue(np.all(z[:,1]==-1e6));self.assertTrue(np.all(q[:,0]==-1e6))
        z,_=typed_pair(a,b,self.p,np.ones(3,bool),'canonical');self.assertEqual(z.tobytes(),a.tobytes())
    def test_loss(self):
        y=np.tile([0,2],4);m=np.array([True,False,True]);a,b=action_loss_parity(self.X,self.t,y,self.p,m)
        self.assertEqual(a,0.);self.assertLess(b,1e-12)
    def test_fit(self):
        y=np.tile([0,2],4);m=np.array([True,False,True]);t,r=fit_tied(self.X,y,np.arange(8),self.p,m,.1,maxiter=20)
        self.assertTrue(np.isfinite(t).all());self.assertEqual(t.shape,self.t.shape)
    def test_flat_sign(self):
        r=RelationRow(1,('the',),('cat',),('in',),('box',),('sat',),self.labels[0]);a=flat_odd(r);b=flat_odd(r.swapped())
        self.assertTrue(np.allclose(a[:D],b[:D]));self.assertTrue(np.allclose(a[D:],-b[D:]))
    def test_fold_budget(self):
        self.assertEqual(fold(self.X[0]).shape,(124,));p=np.r_[np.arange(18)^1,18];self.assertEqual(schema(p)[2],2378)
    def test_canonical_row(self):
        r=RelationRow(1,('the',),('cat',),('in',),('box',),('sat',),self.labels[0])
        self.assertEqual(canonical(r.swapped()),r)
    def test_invalid_schema(self):
        with self.assertRaises(ValueError):schema([1,1,2])
        with self.assertRaises(ValueError):schema([9])
    def test_explicit_tie_action(self):
        a=np.array([[1.,1.,0.]])
        y,z=typed_predict(a,self.p,np.ones(3,bool))
        self.assertEqual(y[0],0);self.assertEqual(z[0],1)
        self.assertNotEqual(np.argmax(a[:,self.p],axis=1)[0],z[0])
