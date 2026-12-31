import unittest,numpy as np
from .test_derived_experience_field import fixture
from .local_derived_risk import LocalDerivedRisk
class LocalRiskTest(unittest.TestCase):
    def test_exact_fresh_and_stale(self):
        c,r,packet=fixture();qual=dict(expected_generation=c.digest(),scope='motion',context='window',predicate='motion');f=LocalDerivedRisk(c,r,**qual);g=LocalDerivedRisk(c,r[::-1],**qual);q=np.array([np.arange(47)/50,np.zeros(47)]);x,a=f.predict(c,q,expected_generation=c.digest());y,b=g.predict(c,q,expected_generation=c.digest());np.testing.assert_array_equal(x,y);np.testing.assert_array_equal(a,b);self.assertTrue(np.all((a>=0)&(a<=1)));self.assertLessEqual(f.cal_loss,f.base.cal_loss+1e-14)
        c.revise((packet(8),),expected_digest=c.digest())
        with self.assertRaises(ValueError):f.predict(c,q,expected_generation=c.digest())
