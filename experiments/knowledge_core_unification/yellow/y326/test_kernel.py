import unittest
import numpy as np
from .kernel import kernel,solve,protected
class Tests(unittest.TestCase):
    def test_exact_old_protection(self):
        A=np.eye(4)[:2];B=np.array([[.6,.0,.8,0],[0,.6,0,.8]])
        Y=np.array([[1.,0.],[0.,1.]]);Z=np.array([[0.,2.],[2.,0.]])
        for kind in ('linear','angular'):
            f,drift,rank,_=protected(A,Y,B,Z,kind);self.assertLessEqual(drift,1e-9);self.assertEqual(rank,2)
            np.testing.assert_allclose(f(A),kernel(A,A,kind)@solve(A,Y,kind),rtol=0.,atol=1e-12)
            self.assertTrue(np.all(np.linalg.eigvalsh(kernel(A,A,kind))>=-1e-12))
if __name__=='__main__':unittest.main()
