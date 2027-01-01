import unittest
import numpy as np
from .partial_chart import *
class TestPartialChart(unittest.TestCase):
    def test_exact_low_rank_affine_inverse(self):
        r=np.random.default_rng(42);q=np.linalg.qr(r.normal(size=(16,2)))[0]
        u=r.normal(size=(60,2));x=u@q.T;M=np.array([[0.,-1.],[1.,0.]])
        y=(u@M)@q.T+np.arange(16)/20
        a,info=qualify(x[:24],y[:24],x[24:44],y[24:44])
        self.assertEqual(info['status'],'qualified')
        np.testing.assert_allclose(a.apply(x[44:]),y[44:],atol=1e-12)
        np.testing.assert_allclose(a.inverse().apply(y[44:]),x[44:],atol=1e-12)
    def test_nonisometry_refusal_and_no_inverse(self):
        r=np.random.default_rng(3);x=r.normal(size=(60,8));y=x*2
        a,info=qualify(x[:24],y[:24],x[24:44],y[24:44])
        self.assertEqual(info['status'],'gram_refused')
        a,info=qualify(x[:24],y[:24],x[24:44],y[24:44],isometric=False)
        self.assertEqual(info['status'],'qualified')
        with self.assertRaises(ValueError):a.inverse()
        with self.assertRaises(ValueError):qualify(x[:24],y[:24],x[:24],y[:24])
if __name__=='__main__':unittest.main()
