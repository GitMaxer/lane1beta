"""Finite exact scope rank, insufficient span, ambiguous near-rank regression."""
import unittest
import numpy as np
from .scope import certify_rows
from ..purple_hkb_boolean_route_jan01.routes import SINGLE_CODES,mask_for,ALL
class Scope(unittest.TestCase):
    def test_exact_allowed_rank2(self):
        D=np.array([[1.,0.,1.,0.],[0.,1.,0.,1.],[2.,-3.,2.,-3.],[-1.,4.,-1.,4.]])
        A=D[:2];b,m=certify_rows(D,A,2)
        self.assertIsNotNone(b);self.assertEqual(m["scope_rank"],2);self.assertEqual(m["fit_rank"],2);self.assertLess(m["scope_uncovered"],1e-10)
        # Exact predictions throughout declared row-space, not globally in
        # ambient coefficient nullspace.
        q=np.array([.2,.3,.5,-.4]);y=A@q;coef=b.T@np.linalg.lstsq(A@b.T,y,rcond=None)[0]
        np.testing.assert_allclose(D@coef,D@q,rtol=0,atol=1e-12)
        self.assertNotEqual(float(coef[0]),float(q[0]))
        b,m=certify_rows(D,A,4);self.assertIsNone(b) # unexplained rank loss is not an exact nullspace
    def test_rank2_insufficient_full4(self):
        D=np.eye(4);A=D[[0,3,0,3]]
        b,m=certify_rows(D,A)
        self.assertIsNone(b);self.assertEqual(m["scope_rank"],4);self.assertEqual(m["fit_rank"],2);self.assertGreater(m["scope_uncovered"],.99)
        q=np.array([.3,.7,-.4,.2]);y=A@q;naive=np.linalg.pinv(A,rcond=1e-7)@y
        np.testing.assert_allclose(A@naive,y,rtol=0,atol=1e-12)
        self.assertGreater(np.max(np.abs(D@naive-D@q)),.6)
    def test_ambiguous_near_rank_and_wrong_span(self):
        D=np.diag([1.,1.,1e-8,0.]);b,m=certify_rows(D,D)
        self.assertIsNone(b);self.assertLess(m["scope_condition"],1e-4)
        D=np.eye(4)[:2];A=np.eye(4)[2:];b,m=certify_rows(D,A)
        self.assertIsNone(b);self.assertGreater(m["fit_outside"],.99)
    def test_phase_partition_disjoint(self):
        r=SINGLE_CODES[0];a=mask_for(ALL,0,r,0);b=mask_for(ALL,0,r,1)
        self.assertFalse((a&b).any());self.assertEqual(int(a.sum()),128);self.assertEqual(int(b.sum()),128)
if __name__=="__main__":unittest.main()
