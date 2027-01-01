"""Actual clocked native component update, fixture-only source scope (not Flat)."""
import unittest
from types import SimpleNamespace
import torch
from test_native_rehearsal_component import ActualCapture
from phase_slab_credit import PhaseSlabCredit,MODES
from ziwago.cortex.spiking_language import _PREDICTIONS

class PhaseComponent(unittest.TestCase):
 def test_actual_full_vocab_matched_norm_no_source_witness(self):
  fixture=ActualCapture();norm=[];angles=[]
  for mode in MODES:
   m,b,l=fixture.fixture();l.learning_rate=.05;bridge=SimpleNamespace(active=SimpleNamespace(pos=0,prefix=()));p=PhaseSlabCredit(mode,bridge,[]);old=l.w_projector.clone()
   with p.scope(l,50256):r=l.learn(b,102,l.token_ids)
   self.assertTrue(r['updated']);self.assertNotIn(l,_PREDICTIONS);self.assertEqual(len(p.receipts),1);q=p.receipts[0];self.assertEqual(q['role'],'ONSET');d=q['local']['certificate'];self.assertFalse(d['rounded_rejected']);norm.append(float((l.w_projector-old).double().norm()));angles.append(d['error_geometry']['angle']);self.assertAlmostEqual(norm[-1],d['actual_norm'],places=6)
  self.assertGreater(min(norm),0);self.assertLess(max(norm)-min(norm),2e-6);self.assertGreater(angles[0],0);self.assertTrue(all(abs(x-angles[0])<1e-8 for x in angles))
