import math,unittest
from balanced_transfer_geometry import geometry
class BalanceTests(unittest.TestCase):
    def test_equal(self):
        r=geometry([1,0,2],[2,0,3],[0,0,1]);self.assertTrue(r['admitted']);self.assertAlmostEqual(r['fraction_of_each_ideal'],1)
        self.assertAlmostEqual(r['protected_support'],0)
    def test_orthogonal(self):
        r=geometry([1,0,2],[0,2,3],[0,0,1]);self.assertTrue(r['admitted']);self.assertAlmostEqual(r['fraction_of_each_ideal'],math.sqrt(.5));self.assertAlmostEqual(r['projected_live_support'],0)
    def test_negative_original(self):
        r=geometry([1,0,2],[-1,2,3],[0,0,1]);self.assertTrue(r['admitted']);self.assertLess(r['projected_live_support'],0);self.assertGreater(r['balanced_live_support'],0);self.assertGreater(r['balanced_teacher_support'],0)
    def test_conflict(self):self.assertFalse(geometry([1,0,2],[-1,0,3],[0,0,1])['admitted'])
    def test_no_residual(self):self.assertFalse(geometry([1,0,2],[0,0,3],[0,0,1])['admitted'])
    def test_invalid(self):
        with self.assertRaises(ValueError):geometry([math.nan,0,2],[0,2,3],[0,0,1])
if __name__=='__main__':unittest.main()
