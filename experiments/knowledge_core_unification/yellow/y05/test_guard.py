"""Numerical control for causal rank-one STOP projector projection."""
import unittest
import torch
from projector_guard import directions

class TestGuard(unittest.TestCase):
    def test_exact_orthogonal_constraint(self):
        x=torch.tensor([1.,2.,3.,4.]);p=[torch.tensor([1.,0.,0.,0.]),torch.tensor([0.,1.,0.,0.])]
        z,g=directions(x,p,'stop_guard');self.assertTrue(torch.equal(z,torch.tensor([0.,0.,3.,4.])));self.assertEqual(g['rank'],2);self.assertEqual(g['requested_norm'],5.);self.assertLess(g['ratio'],1.)
    def test_redundant_prior_no_false_rank(self):
        x=torch.arange(1,9,dtype=torch.float32);p=[torch.eye(8)[0],2*torch.eye(8)[0]];z,r=directions(x,p,'stop_guard');self.assertEqual(r['rank'],1);self.assertEqual(z[0],0.);self.assertTrue(torch.equal(z[1:],x[1:]))
    def test_matched_mass_sham(self):
        x=torch.arange(1,9,dtype=torch.float32);p=[torch.eye(8)[0],torch.eye(8)[1]];z,g=directions(x,p,'stop_guard');s,r=directions(x,p,'mass_sham');self.assertAlmostEqual(float(z.norm()),float(s.norm()),places=5);self.assertEqual(r['rank'],g['rank']);self.assertFalse(torch.equal(z,s))
    def test_cold_and_stock_exact(self):
        x=torch.arange(1,9,dtype=torch.float32);self.assertIs(directions(x,[],'stop_guard')[0],x);self.assertIs(directions(x,[x],'stock')[0],x)
    def test_fully_protected_no_amplification(self):
        x=torch.tensor([1.,0.,0.]);z,r=directions(x,[x],'stop_guard');self.assertTrue(torch.equal(z,torch.zeros_like(x)));self.assertEqual(r['ratio'],0.)
    def test_invalid_refusals(self):
        for x in (torch.zeros(4),torch.ones(4,dtype=torch.float64),torch.full((4,),float('nan'))):
            with self.assertRaises(RuntimeError):directions(x,[],'stop_guard')
        with self.assertRaises(RuntimeError):directions(torch.ones(4),[torch.ones(3)],'stop_guard')

if __name__=='__main__':unittest.main()
