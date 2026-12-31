import unittest
import numpy as np
from ..y332.geometry import old_span,proposal
from .secant import step
class TestSecant(unittest.TestCase):
    def test_baseline_and_exact_secant(self):
        M=np.zeros((4,2));x=np.array([.6,.8,0.,0.]);y=np.array([1.,2.]);Q=old_span([[1,0,0,0]],4)
        A,r=step(M,x,y,Q,1);np.testing.assert_array_equal(A,proposal(M,x,y,Q)[0])
        B,r=step(M,x,y,Q,2);np.testing.assert_allclose(x@B,y,atol=1e-12);np.testing.assert_array_equal(B[0],M[0]);self.assertLessEqual(r['ratio'],2)
    def test_refuse_dependent(self):
        M=np.zeros((4,2));x=np.array([1.,0.,0.,0.]);Q=old_span([x],4);A,r=step(M,x,np.ones(2),Q,2);self.assertFalse(r['applied']);np.testing.assert_array_equal(A,M)
if __name__=='__main__':unittest.main()
