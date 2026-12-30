"""Focused numerical controls for the detached partner factor."""
import unittest
import torch
from factorized import partner_direction

class TestPartnerFactor(unittest.TestCase):
    def test_exact_repeat_and_role_blocks(self):
        x=torch.arange(1,65,dtype=torch.float32).reshape(1,-1)
        g=partner_direction(x,'giver');g2=partner_direction(x.clone(),'giver');r=partner_direction(x,'receiver')
        self.assertTrue(torch.equal(g,g2));self.assertTrue(torch.equal(g[:24],r[24:48]));self.assertEqual(int(torch.count_nonzero(g[24:])),0);self.assertEqual(int(torch.count_nonzero(r[:24])),0);self.assertEqual(int(torch.count_nonzero(r[48:])),0)
        self.assertAlmostEqual(float(g.norm()),1.,places=6);self.assertAlmostEqual(float(r.norm()),1.,places=6)
    def test_distinct_observed_sensory_vectors(self):
        a=partner_direction(torch.eye(64)[0:1],'giver');b=partner_direction(torch.eye(64)[1:2],'giver')
        self.assertFalse(torch.equal(a,b));self.assertGreater(float((a-b).norm()),.05)
    def test_multiple_literal_tokens(self):
        x=torch.eye(64)[:2];v=partner_direction(x,'receiver');r=partner_direction(x.sum(dim=0,keepdim=True),'receiver');self.assertTrue(torch.equal(v,r))
    def test_invalid_factors_refuse(self):
        for x in (torch.zeros(1,64),torch.ones(1,63),torch.ones(1,64,dtype=torch.float64),torch.ones(33,64),torch.full((1,64),float('nan')),torch.empty(0,64)):
            with self.subTest(shape=x.shape,dtype=x.dtype):
                with self.assertRaises(RuntimeError):partner_direction(x,'giver')
        with self.assertRaises(RuntimeError):partner_direction(torch.ones(1,64),'invented-role')

if __name__=='__main__':unittest.main()
