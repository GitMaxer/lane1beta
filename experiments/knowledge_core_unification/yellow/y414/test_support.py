import unittest
from .measure import support
class Test(unittest.TestCase):
 def test_valid_and_invalid(self):
    m=support([0,5,127]);self.assertEqual(m.sum(),3);self.assertTrue(m[127]);self.assertFalse(m[1])
    for invalid in ([128],[-1],[1,1],[True],(1,2)):
        with self.assertRaises(ValueError):support(invalid)
if __name__=='__main__':unittest.main()
