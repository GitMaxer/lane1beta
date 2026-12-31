"""Small algebraic tests, not evidence of native efficacy."""
import unittest
import numpy as np
from .identify import ANCHORS,Response,score


class TestResponse(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42)
        self.x=r.normal(size=(16,8))
        self.w=r.normal(size=(8,8))
        self.bias=r.normal(size=8)
        self.y=np.stack([self.x+(g-.2)*(self.x@self.w+self.bias) for g in ANCHORS])
    def test_exact_dual_primal(self):
        m=Response(self.x,self.y,'candidate',.1)
        x=self.x[0]+.13
        A=self.x-self.x.mean(axis=0)
        s=np.mean(np.sum(A*A,axis=1))
        d=self.y-self.x[None]
        expected=[]
        for r in d:
            W=np.linalg.solve(A.T@A+.1*s*np.eye(A.shape[1]),A.T@(r-r.mean(axis=0)))
            expected.append(x+r.mean(axis=0)+(x-self.x.mean(axis=0))@W)
        np.testing.assert_allclose(m.at_anchors(x),expected,atol=2e-13)
        np.testing.assert_allclose(m.read(x,.45),.5*(expected[0]+expected[1]),atol=2e-13)
    def test_mean_and_identity(self):
        x=self.x[0];g=.55
        d=self.y-self.x[None]
        np.testing.assert_allclose(Response(self.x,self.y,'mean',.01).read(x,g),x+d[1].mean(axis=0))
        np.testing.assert_array_equal(Response(self.x,self.y,'identity',.01).read(x,g),x)
    def test_source_and_gain_controls(self):
        r=np.random.default_rng(77);held=r.normal(size=(8,8));rows=[]
        for i,x in enumerate(held):
            g=(.40,.50,.60,.70)[i%4]
            rows.append((str(i),x,g,x+(g-.2)*(x@self.w+self.bias)))
        c=score(Response(self.x,self.y,'candidate',.01),rows)['mse']
        for mode in ('sham','shared','mean','identity','nearest'):
            self.assertLess(c,score(Response(self.x,self.y,mode,.01),rows)['mse'])
    def test_silent_finite(self):
        x=np.zeros((16,8));y=np.ones((3,16,8))
        m=Response(x,y,'candidate',.01)
        np.testing.assert_array_equal(m.read(x[0],.45),np.ones(8))
        with self.assertRaises(ValueError):m.read(x[0],.1)
        with self.assertRaises(ValueError):m.read(np.array([np.nan]*8),.4)
if __name__=='__main__':unittest.main()
