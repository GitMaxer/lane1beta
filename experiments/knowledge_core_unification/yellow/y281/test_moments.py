import unittest
import numpy as np
from .moments import moments,combine,TransitionMemory
class TestMoments(unittest.TestCase):
    def test_merge_stable(self):
        r=np.random.default_rng(42);x=r.normal(size=(20,8))+1e4;y=x+r.normal(size=x.shape)
        a=moments(x,y);b=combine(moments(x[:6],y[:6]),moments(x[6:],y[6:]))
        self.assertEqual(a.n,b.n);np.testing.assert_allclose(a.G,b.G,atol=2e-8);np.testing.assert_allclose(a.C,b.C,atol=2e-8)
    def test_revoke_reacquire_and_fixed_basis(self):
        r=np.random.default_rng(2);u=np.linalg.qr(r.normal(size=(16,8)))[0];m=TransitionMemory('o','g',u,capacity=4)
        other=TransitionMemory('o','other',u,capacity=4);pin=other.root
        x=r.normal(size=(3,16));y=x*.8
        m.replace('a',0,'p',x,y,expected_root=m.root);m.replace('b',0,'q',x+1,y+1,expected_root=m.root)
        prior=m.root;plan=m.compile(.1,expected_root=prior)
        m.revoke('a',0,'p',expected_root=prior)
        with self.assertRaises(ValueError):m.predict(x,plan,expected_root=m.root)
        with self.assertRaises(ValueError):m.replace('a',0,'p',x,y,expected_root=m.root)
        m.replace('a',1,'new',x,y,expected_root=m.root);p=m.compile(.1,expected_root=m.root)
        np.testing.assert_allclose(p.A,plan.A,atol=1e-12);self.assertEqual(other.root,pin)
        self.assertLessEqual(np.linalg.norm(p.A,2),1+1e-12)
        from dataclasses import replace
        with self.assertRaises(ValueError):m.predict(x,replace(p,A=np.eye(8)),expected_root=m.root)
        z=m.predict(x,p,expected_root=m.root);np.testing.assert_allclose((z-x)@(np.eye(16)-u@u.T),0,atol=1e-12)
    def test_bound_and_failure(self):
        m=TransitionMemory('o','g',np.eye(4),capacity=1);x=np.ones((2,4));m.replace('a',0,'p',x,x,expected_root=m.root);root=m.root
        with self.assertRaises(ValueError):m.replace('b',0,'q',x,x,expected_root=root)
        self.assertEqual(m.root,root)
if __name__=='__main__':unittest.main()
