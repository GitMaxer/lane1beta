import unittest
from predictive_budget import reserve,allocate

class Tests(unittest.TestCase):
    def test_priority(self):
        d,c=allocate([1.,-1.],[1.,2.],.1,0.)
        self.assertEqual(d,(0.,-1.))
        self.assertAlmostEqual(c,.1)
    def test_reserve(self):
        self.assertEqual(allocate([1.],[1.],.2,1.),((0.,),0.))
    def test_full(self):
        d,c=allocate([.2,-.3],[1.,1.],1.,0.)
        self.assertEqual(d,(.2,-.3))
        self.assertAlmostEqual(c,.05)
    def test_forecast(self):
        self.assertAlmostEqual(reserve(0.,1.,.2),.2)
    def test_zero_utility(self):
        self.assertEqual(allocate([1.],[0.],1.,0.),((0.,),0.))
    def test_invalid(self):
        with self.assertRaises(ValueError): allocate([1.],[1.],float('nan'),0.)
