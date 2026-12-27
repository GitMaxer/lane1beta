import unittest
from chemical_learner import ChemicalLearner

class Tests(unittest.TestCase):
    def test_retention(self):
        a=ChemicalLearner(2)
        for _ in range(200): a.step([1,0],.5,1,1,1,1)
        for _ in range(50): a.step([0,1],.5,1,1,1,-1)
        self.assertAlmostEqual(a.step([1,0],.5,1,1,1),1,places=8)
        self.assertLess(a.step([0,1],.5,1,1,1),-.99)
    def test_no_energy(self):
        a=ChemicalLearner(2)
        self.assertIsNone(a.step([1,0],0,0,1,0,1))
        self.assertEqual(a.bank.centers,[])
    def test_no_dopamine(self):
        a=ChemicalLearner(2)
        self.assertIsNone(a.step([1,0],0,0,0,1,1))
    def test_capacity(self):
        a=ChemicalLearner(1)
        a.step([1,0],0,0,1,1,1)
        self.assertIsNone(a.step([0,1],0,0,1,1,-1))
        self.assertEqual(len(a.bank.centers),1)
    def test_prediction_no_weight_change(self):
        a=ChemicalLearner(1)
        a.step([1,0],0,0,1,1,1)
        before=a.bank.weights[:]
        a.step([1,0],0,0,1,1)
        self.assertEqual(before,a.bank.weights)
