import unittest,numpy as np
from context_alignment import align
class ContextTests(unittest.TestCase):
 def test_direction_cosine_and_abstention(self):
    z=align([np.array([1.,-1]),np.array([2.,-2]),np.array([-1.,1]),np.zeros(2)],[True,True,False,True]);self.assertEqual(len(z),3);self.assertAlmostEqual(z[0]['cosine'],1.);self.assertTrue(z[0]['equal_count_both']);self.assertAlmostEqual(z[1]['cosine'],-1.);self.assertFalse(z[1]['equal_count_both'])
if __name__=='__main__':unittest.main()
