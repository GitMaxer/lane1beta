import unittest
import numpy as np
from .project import facet,project
class TestProject(unittest.TestCase):
    def test_exact_and_contraction(self):
        for v in ([0.,0.,0.,0.],[1.,.1,.3,.6],[.5,.1,.2,.2]):np.testing.assert_allclose(facet(v),v,atol=1e-14)
        rng=np.random.default_rng(42)
        for _ in range(500):
            z=rng.normal(size=4)*3.;m=float(rng.random());y=np.r_[m,m*rng.dirichlet(np.ones(3))];p=facet(z)
            self.assertTrue(np.all(p>=0));self.assertLessEqual(p[0],1+1e-12);self.assertAlmostEqual(p[0],float(p[1:].sum()))
            self.assertLessEqual(np.linalg.norm(p-y),np.linalg.norm(z-y)+1e-12)
            np.testing.assert_allclose(facet(p),p,atol=1e-12)
    def test_known_projection(self):
        np.testing.assert_allclose(facet([3.,3.,1.,-2.]),[1,1,0,0]);np.testing.assert_array_equal(facet([-1,-1,-1,-1]),np.zeros(4))
if __name__=='__main__':unittest.main()
