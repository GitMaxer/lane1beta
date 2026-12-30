import unittest,torch
from score_anchor_residual import center,fit_bound,apply
class ScoreAnchor(unittest.TestCase):
 def test_anchor_repair_and_guard(self):
    g=torch.Generator().manual_seed(2);x=torch.randn(4,16,generator=g,dtype=torch.float64);r=center(torch.randn(4,32,generator=g,dtype=torch.float64));f=fit_bound(x,r,'pinv')
    for i in range(4):
        z,m=apply(x[i],f,x,True);self.assertTrue(m['allowed']);self.assertLess(float((z-r[i]).abs().max()),1e-10)
    z,m=apply(10*x[0],f,x,True);self.assertFalse(m['allowed']);self.assertEqual(float(z.norm()),0.)
 def test_zero_rank(self):
    with self.assertRaises(ValueError):fit_bound(torch.zeros(3,3,dtype=torch.float64),torch.ones(3,4,dtype=torch.float64),'ridge')
