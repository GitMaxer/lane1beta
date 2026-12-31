import unittest,math
import torch
from local_margin_credit import waterfill,guarded_scale,gaps

class Tests(unittest.TestCase):
    def test_exact_unbounded_three_tied_rivals(self):
        s=torch.tensor([-1.,0.,0.,-2.])
        h,c=waterfill(s,0,2.,10.,margin=.1)
        self.assertAlmostEqual(float(h[0]),2*.55/3,places=7)
        self.assertAlmostEqual(float(h[1]),-.55/3,places=7)
        self.assertAlmostEqual(float(h[2]),-.55/3,places=7)
        self.assertEqual(float(h[3]),0.)
        scores=s.double()+2*h
        self.assertAlmostEqual(float(gaps(scores[None,:],torch.tensor([0]))[0]),.1,places=7)
        self.assertEqual(c["active_rivals"],2)
    def test_full_vocabulary_bound_and_zero_already_satisfied(self):
        s=torch.zeros(50257);s[0]=-.5;s[50256]=.7;s[2]=.69
        h,c=waterfill(s,0,1.3,.25)
        self.assertLessEqual(float(h.norm()),.25000000001)
        self.assertGreater(float(h[0]-h[50256]),0.)
        x,c=waterfill(torch.tensor([2.,0.,1.]),0,1.,.25)
        self.assertEqual(float(x.norm()),0.)
    def test_guard_clamps_adverse_prior_competition(self):
        s=torch.tensor([[0.,.5,-1.]])
        h=torch.tensor([.4,-.4,0.],dtype=torch.float64)
        alpha,floor,positive=guarded_scale(s,torch.tensor([1]),torch.tensor([1.]),h)
        self.assertTrue(bool(positive[0]))
        self.assertAlmostEqual(alpha,.5625,places=5)
        after=s.double()+alpha*h
        self.assertGreaterEqual(float(gaps(after,torch.tensor([1]))[0]),float(floor[0])-2.1e-6)
    def test_wrong_rows_not_false_protection(self):
        alpha,floor,positive=guarded_scale(torch.tensor([[1.,0.,-1.]]),torch.tensor([1]),
                               torch.tensor([1.]),torch.tensor([.4,-.4,0.]))
        self.assertFalse(bool(positive[0]));self.assertEqual(alpha,1.)
    def test_nonfinite_and_bad_dimensions_rejected(self):
        with self.assertRaises(ValueError):waterfill(torch.tensor([float("nan"),1.]),0,1.,1.)
        with self.assertRaises(ValueError):guarded_scale(torch.zeros(2,3),torch.tensor([0]),torch.ones(2),torch.zeros(3))

if __name__=="__main__":unittest.main()
