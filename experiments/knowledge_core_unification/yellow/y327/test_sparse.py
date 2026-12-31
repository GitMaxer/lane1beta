import unittest
import numpy as np
from .sparse import selected
class Tests(unittest.TestCase):
    def test_equal_dose_key_only(self):
        patterns=set()
        for s in range(32):
            for zone in (0,1):
                for salt in (None,0,1,2):
                    key=('scope','role',str(s));ia=selected(key,zone,salt)
                    self.assertEqual(ia,selected(key,zone,salt))
                    self.assertEqual(len(set(ia)),8);self.assertTrue(all(0<=j<128 for j in ia))
                    q=np.zeros(128);q[ia]=.7
                    self.assertAlmostEqual(q.sum(),5.6)
                    self.assertAlmostEqual(np.linalg.norm(q),.7*np.sqrt(8))
                    patterns.add(tuple(sorted(ia)))
        self.assertEqual(len(patterns),32*2*4)
        with self.assertRaises(ValueError):selected(('key',),2,None)
if __name__=='__main__':unittest.main()
