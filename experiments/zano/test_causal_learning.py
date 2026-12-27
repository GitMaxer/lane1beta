import unittest
from causal_learning import Synapse, update, consolidate
class Tests(unittest.TestCase):
    def test_gate(self):
        self.assertEqual(update(Synapse(0,0),1,1,0).weight,0)
    def test_sign(self):
        s=Synapse(0,0)
        self.assertGreater(update(s,1,1,1).weight,0)
        self.assertLess(update(s,1,1,-1).weight,0)
    def test_delayed_credit(self):
        s=update(Synapse(0,0),1,1,0)
        self.assertGreater(update(s,0,0,1).weight,0)
    def test_protection(self):
        s=Synapse(.5,0,importance=1)
        self.assertLess(update(s,0,0,0).weight,s.weight)
    def test_consolidation(self):
        self.assertEqual(consolidate(Synapse(.4,0),2).anchor,.4)
    def test_bounds(self):
        self.assertEqual(update(Synapse(.9,0),1,1,1,lr=100).weight,1)
    def test_zero_time(self):
        s=Synapse(.2,.1,.3,.4,1)
        self.assertEqual(update(s,1,1,1,dt=0),s)
    def test_invalid(self):
        with self.assertRaises(ValueError): update(Synapse(0,0),1,1,1,dt=-1)
