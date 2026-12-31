import unittest,numpy as np
from .reliable_chart_delta import principal_delta
class ChartDeltaTests(unittest.TestCase):
    def test_exact_and_partial_projectors(self):
        rng=np.random.default_rng(26);u,_=np.linalg.qr(rng.normal(size=(47,14)));v,_=np.linalg.qr(rng.normal(size=(47,14)))
        x=rng.normal(size=(21,47));z=principal_delta(u,v)
        np.testing.assert_allclose(z.project(x,u),(x@v)@v.T,atol=2e-12)
        for k in (0,1,4,8,14):
            p=z.select(list(range(k))).project(np.eye(47),u)
            np.testing.assert_allclose(p,p.T,atol=1e-12)
            np.testing.assert_allclose(p@p,p,atol=1e-12)
            self.assertAlmostEqual(float(np.trace(p)),14.,places=9)
        np.testing.assert_allclose(z.select([]).project(x,u),(x@u)@u.T,atol=1e-12)
        with self.assertRaises(ValueError):z.a.setflags(write=True)
        with self.assertRaises(ValueError):z.project(x,u[:,::-1])
    def test_shared_axes_cancel(self):
        u=np.eye(47)[:,:14];v=u.copy();v[:,0]=np.eye(47)[:,15]
        d=principal_delta(u,v)
        self.assertEqual(d.rank,1)
        np.testing.assert_allclose(d.project(np.eye(47),u),v@v.T,atol=1e-12)
        self.assertLess(d.coordinates,v.size)
