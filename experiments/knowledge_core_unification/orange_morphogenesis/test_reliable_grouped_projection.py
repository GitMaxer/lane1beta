import unittest,numpy as np
from .test_derived_experience_field import fixture
from .grouped_derived_field import GroupedDerivedField
from .reliable_grouped_projection import ReliableGroupedProjection
class ReliableGroupedProjectionTest(unittest.TestCase):
    def test_cal_and_fit_crossfit_current_guard(self):
        c,r,packet=fixture();extra=tuple(x.receipt for x in c.revise((packet(8),packet(9)),expected_digest=c.digest()));r=r+extra;qual=dict(expected_generation=c.digest(),scope='motion',context='window',predicate='motion');m=GroupedDerivedField(c,r,**qual);q=np.array([np.arange(47)/50,np.zeros(47)]);f=m.predict(c,q,expected_generation=c.digest());
        for mode in ('cal','fit_crossfit'):
            p=ReliableGroupedProjection(c,m,expected_generation=c.digest(),basis_mode=mode);np.testing.assert_allclose(p.basis.T@p.basis,np.eye(47),atol=1e-12,rtol=0);np.testing.assert_array_equal(p.predict(c,q,expected_generation=c.digest(),rank=47),f);self.assertLessEqual(p.cal_scores[p.rank],p.cal_full*(1+p.loss_budget)+1e-14);self.assertFalse(p.basis.flags.writeable)
        c.revise(revocations=(r[0],),expected_digest=c.digest())
        with self.assertRaises(ValueError):p.predict(c,q,expected_generation=c.digest())
