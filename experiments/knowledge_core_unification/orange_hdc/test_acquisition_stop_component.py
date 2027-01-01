"""Actual native clocked component preflight for existing diagnostic_zero path."""
import unittest
import torch
from test_native_rehearsal_component import ActualCapture
from local_margin_credit import CreditPolicy
from ziwago.cortex.spiking_language import _PREDICTIONS
from test_wave35_historical_dendritic_credit import sha
class ZeroCredit(unittest.TestCase):
    def test_native_zero_writer(self):
        m,a,l=ActualCapture().fixture();orig=l.w_projector.clone()
        p=CreditPolicy('diagnostic_zero',cap=256,dose=0.)
        with p.scope(l,50256):r=l.learn(a,102,l.token_ids)
        self.assertTrue(r['updated']);self.assertEqual(len(p.receipts),1)
        self.assertEqual(p.receipts[0]['local']['applied_norm'],0)
        self.assertEqual(p.receipts[0]['local']['requested_norm'],0)
        self.assertTrue(torch.equal(l.w_projector,orig));self.assertNotIn(l,_PREDICTIONS)
