import unittest
import torch
from late_margin_credit import LateMarginCredit
from local_margin_credit import waterfill
from test_native_rehearsal_component import ActualCapture
class LateMargin(unittest.TestCase):
    def test_exact_native_and_math(self):
        x=torch.tensor([.04,0.,-.1],dtype=torch.float32)
        h,_=waterfill(x,0,1.,1.,margin=.03);self.assertEqual(float(h.norm()),0.)
        h,_=waterfill(x,0,1.,1.,margin=.1);self.assertGreater(float(h.norm()),0.)
        m,a,l=ActualCapture().fixture();p=LateMarginCredit(.03)
        with p.scope(l,50256):r=l.learn(a,102,l.token_ids)
        self.assertTrue(r['updated']);d=p.receipts[0]['local']
        self.assertEqual(d['certificate']['requested_target_margin'],.03)
        self.assertLessEqual(d['applied_norm'],d['certificate']['stock_budget']+2e-6)
