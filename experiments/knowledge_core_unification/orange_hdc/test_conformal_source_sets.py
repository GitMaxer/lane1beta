import unittest,math,numpy as np
from conformal_source_sets import threshold,fit,predict
class Conformal(unittest.TestCase):
 def test_exact_finite_quantile_and_ties(self):
    q,k=threshold([.1,.2,.3,.4],.1);self.assertEqual(k,5);self.assertTrue(math.isinf(q))
    q,k=threshold([.1,.2,.3,.4],.25);self.assertEqual((q,k),(.4,4))
    z=np.array([[.9,.8,.2],[.7,.7,.1]]);q,k=fit(z,np.array([0,1]),'relative',.5);self.assertEqual(q,0.);self.assertTrue(np.array_equal(predict(z,'relative',q),np.array([[True,False,False],[True,True,False]])))
    self.assertTrue(predict(z,'absolute',float('inf')).all())
