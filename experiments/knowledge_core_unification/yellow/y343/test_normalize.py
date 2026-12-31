import unittest
import numpy as np
from .normalize import normalize
class TestNormalize(unittest.TestCase):
    def test_gain_and_refusal(self):
        Q=np.array([[1.],[0.]]);M=np.array([[1.],[0.]])
        x=np.array([.6,.8]);y,r=normalize(x,M,Q);np.testing.assert_allclose(y,[1.]);self.assertEqual(r,.6)
        x=np.array([.3,np.sqrt(.91)]);y,r=normalize(x,M,Q);np.testing.assert_allclose(y,[.6])
        x=np.array([.1,np.sqrt(.99)]);self.assertIsNone(normalize(x,M,Q)[0])
    def test_invalid(self):
        with self.assertRaises(ValueError):normalize(np.ones(2),np.eye(2),np.eye(2))
if __name__=='__main__':unittest.main()
