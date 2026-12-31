import unittest
import numpy as np
from .credit_audit import proposed
class Test(unittest.TestCase):
    def test_support(self):
        w=np.array([[.25,.25,.5,0]],dtype='<f4');tr=np.ones_like(w);idx=np.array([[1,2,3,4]])
        c=np.zeros(128,dtype='<f4');c[1]=1.;c[2]=-1.;q=proposed(w,tr,idx,c,.1,.5,.5)
        self.assertAlmostEqual(float(q.sum()),1.,places=6);self.assertEqual(q[0,3],0.);self.assertTrue(q[0,0]>w[0,0])
        c[2]=-100.;np.testing.assert_array_equal(proposed(w,tr,idx,c,.1,.5,.5),w)
        c[:]=0;np.testing.assert_array_equal(proposed(w,tr,idx,c,.1,.5,.5),w)
