import unittest
import numpy as np
from .geometry import feature,old_span,proposal
from ..y323.operator import proposal as base_proposal
class TestGeometry(unittest.TestCase):
    def test_common_mode(self):
        a=np.zeros((2,128));a[0,4]=.7;a[1,8]=.6
        x=feature(a,'centered');b=a+np.array([[7.],[5.]])
        np.testing.assert_allclose(x,feature(b,'centered'),atol=1e-14)
        self.assertIsNone(feature(np.ones((2,128)),'centered'))
    def test_generalize_and_protect(self):
        rng=np.random.default_rng(42);x=rng.normal(size=128);x/=np.linalg.norm(x);y=rng.normal(size=8);M=np.zeros((128,8));a,applied=proposal(M,x,y)
        np.testing.assert_array_equal(a,base_proposal(M,x,y)[0]);self.assertTrue(applied)
        v=rng.normal(size=256);v/=np.linalg.norm(v);w=rng.normal(size=256);w/=np.linalg.norm(w);Q=old_span([v],256)
        M=np.zeros((256,8));M,_=proposal(M,v,y);N,applied=proposal(M,w,-y,Q)
        np.testing.assert_allclose(v@M,v@N,atol=1e-12);self.assertTrue(applied)
if __name__=='__main__':unittest.main()
