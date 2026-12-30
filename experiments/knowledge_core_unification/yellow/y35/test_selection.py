import unittest,numpy as np
from selection import choose,margins
class Test(unittest.TestCase):
    def test_interference_and_quota(self):
        names=("a","b","c","d");S=np.array([[0,1],[1,0],[1,0],[0,1.]],float);y=np.array([0,0,0,1]);D=np.zeros((4,4,2))
        D[0,0,0]=2;D[0,1,1]=3;D[1,0,0]=1.5
        D[2,2,1]=4;D[3,0,0]=.2
        r=choose(names,S,y,D,[0,0,1,1],quota=1)
        self.assertEqual(r["chosen"],["b","d"]);self.assertFalse(r["execution_permitted"])
        self.assertTrue(np.array_equal(S,np.array([[0,1],[1,0],[1,0],[0,1.]])))
    def test_reject_bad(self):
        with self.assertRaises(ValueError):choose(("a",),np.zeros((1,2)),[0],np.zeros((1,1,2)),[0],quota=1)
        with self.assertRaises(ValueError):choose(("a","b"),np.ones((2,2)),[0,0],np.full((2,2,2),np.nan),[0,1],quota=1)
    def test_margin_multiclass(self):
        np.testing.assert_array_equal(margins(np.array([[2.,1.,3.],[1,4,2]]),[0,1]),[-1,2])
if __name__=="__main__":unittest.main()
