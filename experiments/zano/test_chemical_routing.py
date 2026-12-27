import unittest
from chemical_routing import select,plasticity
class Tests(unittest.TestCase):
    def test_novelty(self):
        self.assertEqual(select([.35],None,2,0,0,1,True),0)
        self.assertEqual(select([.35],None,2,1,0,1,True),1)
    def test_inertia(self):
        self.assertEqual(select([.2,.1],0,2,0,0,1),0)
        self.assertEqual(select([.2,.1],0,2,0,1,1),1)
    def test_energy(self):
        self.assertIsNone(select([],None,2,0,0,.2,True))
    def test_capacity(self):
        self.assertIsNone(select([1],None,1,0,0,1,True))
    def test_readonly(self):
        self.assertIsNone(select([],None,2,0,0,1))
    def test_credit(self):
        self.assertEqual(plasticity(0,1),0)
        self.assertEqual(plasticity(1,0),0)
        self.assertAlmostEqual(plasticity(.5,.5),.025)
    def test_invalid(self):
        with self.assertRaises(ValueError): select([],None,2,float('nan'),0,1)
