import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import sample
from ..y266.test_gain import fixture
from .controller import quadratic_interval,choose

class ControllerTests(unittest.TestCase):
    def test_quadratic(self):
        for a,b,c in ((1.,-1.,.16),(0.,2.,-1.),(0.,0.,-.1),(1.,0.,1.)):
            r=quadratic_interval(a,b,c)
            t=np.linspace(0,1,10001);actual=a*t*t+b*t+c<=1e-12
            if r is None:self.assertFalse(actual.any())
            else:
                lo,hi=r;pred=(t>=lo-1e-12)&(t<=hi+1e-12)
                np.testing.assert_array_equal(pred,actual)
    def test_actual_support(self):
        rng,u,m,p,cal,act=fixture(21581,256,0.)
        # Search only test fixture states, never adjust the algorithm or threshold.
        for i in range(64):
            q=sample(rng,u);g=float(rng.uniform(.1,.9));ng=float(rng.uniform(.1,.9))
            c=choose(p,q,g,next_plan=p,next_gain=ng)
            if c.vector is not None:
                self.assertFalse(c.execution_permitted);self.assertLessEqual(c.distance,.15+1e-12)
                self.assertIsNotNone(p.read(c.vector,ng)[1])
                np.testing.assert_allclose(c.vector,act(q,c.chosen),atol=1e-8,rtol=0.)
        a=m.active('ctx','gain1')[0];m.revoke(a.pin)
        self.assertEqual(choose(p,q,g).status,'unqualified_or_stale')
if __name__=='__main__':unittest.main()
