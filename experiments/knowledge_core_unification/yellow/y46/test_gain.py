import unittest,numpy as np
from local_gain import solve,objective
class Test(unittest.TestCase):
    def test_pure_help(self):
        S=np.array([[0.,2.]]);D=np.array([[4.,0.]])
        r=solve(S,[0],D,S[0],0,D[0]);self.assertEqual(r["alpha"],1.)
    def test_pure_harm(self):
        S=np.array([[2.,0.]]);D=np.array([[-4.,0.]])
        r=solve(S,[0],D,S[0],0,D[0]);self.assertEqual(r["alpha"],0.)
    def test_interior(self):
        S=np.array([[.4,0.]])
        D=np.array([[-2.,0.]])
        r=solve(S,[0],D,np.array([0.,1.]),0,np.array([3.,0.]))
        grid=np.linspace(0,1,10001);v=min(objective(a,S,[0],D,np.array([0.,1.]),0,np.array([3.,0.]))for a in grid)
        self.assertLessEqual(r["objective"],v+1e-9);self.assertGreater(r["alpha"],0.);self.assertLess(r["alpha"],1.)
    def test_invalid(self):
        with self.assertRaises(ValueError):solve(np.zeros((1,2)),[0],np.full((1,2),np.nan),np.zeros(2),0,np.zeros(2))
if __name__=="__main__":unittest.main()
