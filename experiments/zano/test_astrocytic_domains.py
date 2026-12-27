import unittest
from astrocytic_domains import Domain,step,modulation

class Tests(unittest.TestCase):
    def test_silence(self):
        self.assertEqual(step(Domain(),0.),Domain())
    def test_lag(self):
        s=step(Domain(),1.)
        self.assertGreater(s.glutamate,0.)
        self.assertEqual(s.calcium,0.)
        self.assertEqual(s.dserine,0.)
    def test_recovery(self):
        s=Domain()
        for _ in range(2000): s=step(s,1.)
        self.assertGreater(modulation(s),1.)
        self.assertLess(s.energy,1.)
        for _ in range(5000): s=step(s,0.)
        self.assertGreater(s.energy,.99)
        self.assertLess(s.dserine,.001)
    def test_zero_time(self):
        s=Domain(.2,.3,.4,.5)
        self.assertEqual(step(s,1.,0.),s)
