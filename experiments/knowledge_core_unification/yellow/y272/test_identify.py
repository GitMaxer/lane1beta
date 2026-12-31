"""Numerical/control fixtures only, not native evidence."""
import unittest
import numpy as np
from .identify import Direct,evaluate,ANCHORS

class TestOdd(unittest.TestCase):
    def test_direct_rectangular(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(12,5));y=rng.normal(size=(3,12,9))
        d=Direct(x,y,.1);A=x-x.mean(0);s=np.mean(np.sum(A*A,axis=1));q=x[0]+.1
        expected=[]
        for r in y:
            B=np.linalg.solve(A.T@A+.1*s*np.eye(5),A.T@(r-r.mean(0)))
            expected.append(r.mean(0)+(q-x.mean(0))@B)
        for g,v in zip(ANCHORS,expected):np.testing.assert_allclose(d.read(q,g),v,atol=2e-13)
        np.testing.assert_allclose(d.read(q,.45),.5*(expected[0]+expected[1]),atol=2e-13)
    def test_complete_controls_and_refusal(self):
        rng=np.random.default_rng(73);rows=[]
        for part,n in (('fit',12),('val',8),('gaincal',8),('held',8)):
            for i in range(n):
                x=rng.normal(size=16);u=rng.normal(size=8)
                for g in (ANCHORS if part in ('fit','val') else (.4,.5,.6,.7)[i%4:i%4+1]):
                    rows.append(dict(split=part,source=f'{part}:{i}',gain=g,x=x,y=x*g/.2,input=u,odd_norm=[1,2],even_norm=[5,5]))
        r=evaluate(rows);self.assertEqual(r['status'],'diagnostic');self.assertFalse(r['gate'])
        self.assertLess(r['results']['fixed_gain']['held']['mse'],1e-28)
        self.assertEqual(evaluate(rows[:-1])['status'],'phase_refused')
if __name__=='__main__':unittest.main()
