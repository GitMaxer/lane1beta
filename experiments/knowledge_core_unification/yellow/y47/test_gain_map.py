import unittest,torch
from population_gain import population_gain
class Test(unittest.TestCase):
    def test_exact_symmetric(self):
        torch.manual_seed(9);x=torch.randn(516);g=torch.randn(516);y=population_gain(x,.25)
        self.assertTrue(torch.equal(y[:384],x[:384]));self.assertTrue(torch.equal(y[512:],x[512:]));self.assertTrue(torch.equal(y[384:512],x[384:512]*.25))
        self.assertAlmostEqual(float(y.double()@g.double()),float(x.double()@population_gain(g,.25).double()),places=10)
        self.assertIs(population_gain(x,1),x)
    def test_zero_and_batch(self):
        x=torch.ones(3,516);y=population_gain(x,0.)
        self.assertEqual(int(y[:,384:512].count_nonzero()),0);self.assertEqual(int(y[:,:384].count_nonzero()),3*384)
    def test_invalid(self):
        with self.assertRaises(RuntimeError):population_gain(torch.zeros(517),.25)
if __name__=="__main__":unittest.main()
