import unittest
from phase_route import phase_allowed
class Tests(unittest.TestCase):
    def test_exact_native_phase_table(self):
        for p in (0,1,7):
            self.assertFalse(phase_allowed('context',p))
            self.assertTrue(phase_allowed('fact',p))
            self.assertEqual(phase_allowed('onset',p),p==0)
            self.assertEqual(phase_allowed('continuation',p),p>0)
    def test_invalid_phase(self):
        for m,p in [('unknown',0),('fact',True),('fact',-1),('fact',1.0)]:
            with self.assertRaises(RuntimeError):phase_allowed(m,p)
if __name__=='__main__':unittest.main()
