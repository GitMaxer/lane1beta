import math
import random
import unittest
from graph_chemistry import diffuse, occupancy

class ChemistryTests(unittest.TestCase):
    def test_mass_and_positivity(self):
        rng = random.Random(42)
        for _ in range(100):
            x = [rng.random() for _ in range(12)]
            y = diffuse(x, [(i,i+1,rng.random()) for i in range(11)], 100)
            self.assertAlmostEqual(sum(x),sum(y),places=12)
            self.assertGreaterEqual(min(y),0)
    def test_pair_exact(self):
        y = diffuse([1,0],[(0,1,0.2)],3)
        self.assertAlmostEqual(y[0],(1+math.exp(-1.2))/2)
    def test_disconnected(self):
        self.assertEqual(diffuse([1,0,4],[(0,1,1)],10)[2],4)
    def test_receptor_semigroup(self):
        a = occupancy(0.1,2,0.3,0.2,10)
        b = occupancy(occupancy(0.1,2,0.3,0.2,4),2,0.3,0.2,6)
        self.assertAlmostEqual(a,b)
    def test_receptor_intervention(self):
        self.assertGreater(occupancy(0,2,1,1,1),occupancy(0,0,1,1,1))
    def test_invalid(self):
        with self.assertRaises(ValueError): diffuse([1,0],[(0,1,1),(1,0,1)],1)
        with self.assertRaises(ValueError): occupancy(1.1,1,1,1,1)

if __name__ == '__main__': unittest.main()
