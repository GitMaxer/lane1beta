"""Small audited branch-credit diagnostic tests (standard library unittest)."""
import math
import unittest
import torch

from branch_credit_probe import exact_oracle, rank_int, row_bits
from ziwago.core.dendrite import DendriticTree

class BandwidthTests(unittest.TestCase):
    def test_exact_rank(self):
        self.assertEqual(rank_int([]),0)
        self.assertEqual(rank_int([[0,0],[0,0]]),0)
        self.assertEqual(rank_int([[1,1],[1,1]]),1)
        self.assertEqual(rank_int([[1,1],[1,0]]),2)
        self.assertEqual(rank_int([[1,1],[1,-1]]),2)
        with self.assertRaises(ValueError):
            rank_int([[1,1],[1]])

    def test_coactive_opposite_contrast_not_in_span(self):
        m=[0,1,1,0,1,1,0]
        d=[0,1,-1,0,0,0,0]
        self.assertEqual(sum(a*b for a,b in zip(m,d)),0)
        self.assertEqual(rank_int([m]),1)
        self.assertEqual(rank_int([m,d]),2)
        self.assertEqual(rank_int([m,[0,0,1,0,0,1,0],d]),3)

    def test_bit_encoding(self):
        self.assertEqual(row_bits(torch.tensor([[0,1,0,1,0,1,0],[1,1,1,1,1,1,1]])),[42,127])
        with self.assertRaises(ValueError):
            row_bits(torch.tensor([[0.,0.,0.,0.,0.,0.,float('nan')]]))

    def test_signed_clipping_matches_native_writer(self):
        tree=DendriticTree(2,8,n_branch=7)
        before=torch.zeros(2,7)
        before[0,0]=1.5
        before[0,1]=-1.5
        mask=torch.zeros(1,2,7)
        mask[0,0,:2]=1.
        for sign in (-1,1):
            tree.w_apical_gate=before.clone()
            error=torch.tensor([[sign*.5,0.]])
            want,unc,exp,applied=exact_oracle(before,error,mask,.75,.0015)
            val=tree.learn_apical_gate(error,f_mod=.75,on_evidence=mask)
            self.assertTrue(torch.equal(tree.w_apical_gate,exp))
            self.assertEqual(val,float(want.abs().mean()))
            self.assertEqual(int(applied.count_nonzero()),1)
            self.assertEqual(float(torch.sign(applied[0,0]+applied[0,1])),sign)
            self.assertEqual(int(((unc< -1.5)|(unc>1.5)).sum()),1)

    def test_zero_mask(self):
        tree=DendriticTree(2,8,n_branch=7)
        before=tree.w_apical_gate.clone()
        error=torch.tensor([[1.,-1.]])
        mask=torch.zeros(1,2,7)
        want,unc,after,applied=exact_oracle(before,error,mask,1.,.0015)
        self.assertTrue(torch.equal(before,after))
        self.assertEqual(int(applied.count_nonzero()),0)
        self.assertEqual(tree.learn_apical_gate(error,on_evidence=mask),0.)
        self.assertTrue(torch.equal(tree.w_apical_gate,before))

    def test_rounding_can_zero_credit(self):
        before=torch.ones(2,7)
        error=torch.tensor([[1e-20,-1e-20]])
        m=torch.ones(1,2,7)
        want,_,after,delta=exact_oracle(before,error,m,1.,.0015)
        self.assertEqual(int(want.count_nonzero()),14)
        self.assertEqual(int(delta.count_nonzero()),0)
        self.assertTrue(torch.equal(before,after))

    def test_oracle_refuses_unqualified(self):
        before=torch.zeros(2,7)
        error=torch.ones(1,2)
        mask=torch.ones(1,2,7)
        for args in [(before,error,mask,0.,.0015),
                     (before,error,mask,float("nan"),.0015),
                     (before,error,mask,1.,-.0015),
                     (before,error*float("inf"),mask,1.,.0015),
                     (before,error,mask*.5,1.,.0015),
                     (before+2.,error,mask,1.,.0015),
                     (before,error,mask[:,:,:-1],1.,.0015)]:
            with self.assertRaises(ValueError):
                exact_oracle(*args)

if __name__=="__main__":
    unittest.main()
