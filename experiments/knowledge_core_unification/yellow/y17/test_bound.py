import math,unittest
import numpy as np
from pair_bound import minimum_pair_norm
class Tests(unittest.TestCase):
    def test_exact_orthogonal_two_active(self):
        n,k=minimum_pair_norm([1,0],[0,1],1.,2.)
        self.assertAlmostEqual(n,math.sqrt(5));self.assertEqual(k,'both')
    def test_origin_and_single(self):
        self.assertEqual(minimum_pair_norm([1,0],[0,1],-1.,-2.),(0.,'none'))
        self.assertEqual(minimum_pair_norm([1,0],[0,1],1.,-2.),(1.,'single0'))
    def test_rank_deficient_and_near_collinear(self):
        self.assertEqual(minimum_pair_norm([1,0],[-1,0],1.,1.)[0],None)
        self.assertAlmostEqual(minimum_pair_norm([1,0],[1,0],1.,2.)[0],2.)
        n,k=minimum_pair_norm([1,0],[-1,.01],1.,1.)
        self.assertAlmostEqual(n,math.sqrt(40001),places=6);self.assertEqual(k,'both')
if __name__=='__main__':unittest.main()
