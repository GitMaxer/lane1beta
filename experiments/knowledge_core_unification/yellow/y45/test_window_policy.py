import unittest,numpy as np
from window_policy import average_rank,propose
class Test(unittest.TestCase):
    def test_ties(self):np.testing.assert_equal(average_rank([1,1,3]),[1.5,1.5,3])
    def test_support(self):
        S=np.array([[0.,1.],[1.,0.]]);D=np.zeros((2,2,2));D[0,0,0]=2;D[1,0,1]=3
        args=([.2,.3,.5],[[None],["a"],["b"]],["a","b"],S,[0,0],D,[1.,1.])
        n=propose(*args,"native");b=propose(*args,"benefit")
        np.testing.assert_allclose(n["probabilities"],[.2,.3,.5]);self.assertGreaterEqual(b["probabilities"][0],.1);self.assertAlmostEqual(sum(b["probabilities"]),1.);self.assertFalse(b["execution_permitted"])
        self.assertEqual(b["qualified"],[0,1,1]);self.assertGreater(b["utilities"][1],b["utilities"][2])
    def test_no_authority(self):
        r=propose([.2,.8],[[None],[None]],["a"],np.array([[1.,0.]]),[0],np.zeros((1,1,2)),[0.],"benefit")
        np.testing.assert_allclose(r["probabilities"],[.2,.8])
if __name__=="__main__":unittest.main()
