import unittest
import numpy as np
from .envelope import bernstein_power,evaluate,constant_bound,varying_bound,norm
class TestEnvelope(unittest.TestCase):
    def test_noncommuting(self):
        a=np.array([[.4,1.],[0,.8]]);b=np.array([[.6,0.],[-1.,.5]])
        self.assertFalse(np.allclose(a@b,b@a))
        for h in range(1,7):
            c=bernstein_power(a,b,h);r=constant_bound(a,b,h,5)
            for t in np.linspace(0,1,101):
                v=np.linalg.matrix_power((1-t)*a+t*b,h)
                np.testing.assert_allclose(evaluate(c,t),v,atol=2e-12)
                self.assertLessEqual(norm(v),r['upper']+1e-12)
            self.assertLessEqual(r['lower'],r['upper']+1e-12)
            self.assertTrue(all(y<=x+1e-12 for x,y in zip(r['upper_by_depth'],r['upper_by_depth'][1:])))
    def test_varying_corner(self):
        rng=np.random.default_rng(42);a=[rng.normal(size=(4,4))*.5 for _ in range(3)]
        r=varying_bound(a,4)
        for _ in range(200):
            p=np.eye(4)
            for _ in range(4):p=p@np.einsum('n,nij->ij',rng.dirichlet(np.ones(3)),a)
            self.assertLessEqual(norm(p),r['upper']+1e-12)
        q=np.eye(4)
        for i in r['corner_witness']:q=q@a[i]
        self.assertAlmostEqual(norm(q),r['upper'])
    def test_transient(self):
        a=np.array([[.5,2.],[0,.5]])
        self.assertGreater(norm(a),1)
        self.assertLess(norm(np.linalg.matrix_power(a,8)),1)
        self.assertLess(constant_bound(a,a,8)['upper'],1)
if __name__=='__main__':unittest.main()
