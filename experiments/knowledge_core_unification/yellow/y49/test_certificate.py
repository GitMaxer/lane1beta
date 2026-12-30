import unittest,numpy as np
from scalar_certificate import cap
class Test(unittest.TestCase):
    def test_exact(self):
        S=np.array([[.25,0.,-.5],[0.,1.,0.]]);D=np.array([[-.8,0.,.1],[0.,0.,0.]])
        r=cap(S,[0,1],D,"floor",tau=.05);self.assertAlmostEqual(r["cap"],.25);self.assertEqual(r["binding"],(0,1))
        self.assertAlmostEqual(cap(S,[0,1],D,"no_cross")["cap"],.3125)
    def test_zero_conflict(self):
        r=cap(np.array([[.01,0.]]),[0],np.array([[-1.,0.]]))
        self.assertEqual(r["cap"],0);self.assertFalse(r["feasible_quarter"])
    def test_no_protected(self):
        self.assertEqual(cap(np.array([[0.,1.]]),[0],np.array([[2.,0.]]))["cap"],1.)
if __name__=="__main__":unittest.main()
