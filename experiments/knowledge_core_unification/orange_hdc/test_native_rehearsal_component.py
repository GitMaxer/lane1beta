"""Actual clocked native MoE/SLL component preflight, not full Flat owner."""
import unittest
import numpy as np
import torch
from test_wave35_historical_dendritic_credit import owner,step,sha
from ziwago.cortex.spiking_language import SpikingLanguageLoop,_PREDICTIONS
from native_rehearsal_capture import CaptureCredit
from local_margin_credit import CreditPolicy
from native_flat_scope import t_sha

class ActualCapture(unittest.TestCase):
 def fixture(self):
  torch.manual_seed(953);m=owner()
  for c in m.columns:
   c.branch_credit_bool_enabled=True;c.pyr.cfg.c_m=.1;c.w_ff.w_slow.fill_(2.);c.w_ff.mask.fill_(True);c.w_ff.enable_block_sparse=False;c.dendrite.plateau.fill_(4.)
  a=step(m,1,torch.ones(8)*3.)
  for c in m.columns:c.dendrite.plateau.zero_()
  b=step(m,2,torch.ones(8)*3.);b.zone_event_frames=tuple(a.zone_event_frames)+tuple(b.zone_event_frames);self.assertTrue(any((f.mesh_final_source>=0).any()for f in b.zone_event_frames));l=SpikingLanguageLoop(m,seed=20,projector_optimizer='sgd',projector_weight_decay=0.);l.ensure_tokens(list(range(50257)));l.representation_updates_enabled=False;l.mesh_synapse_updates_enabled=False;l.predict(b,l.token_ids);self.assertTrue(l.last_spike_nonzero);return m,b,l
 def test_actual_full_vocab_capture_exact_stock_waterfill(self):
  m,a,l=self.fixture();ref,b,k=self.fixture();self.assertEqual(sha(m),sha(ref));self.assertTrue(torch.equal(l.w_projector,k.w_projector));before=l.w_projector.clone();c=CaptureCredit();c.capture_on=True;p=CreditPolicy('waterfill',cap=256)
  with c.scope(l,50256):r=l.learn(a,102,l.token_ids)
  with p.scope(k,50256):s=k.learn(b,102,k.token_ids)
  self.assertEqual(r,s);self.assertTrue(r['updated']);self.assertEqual(c.receipts,p.receipts);self.assertTrue(torch.equal(l.w_projector,k.w_projector));self.assertEqual(sha(m),sha(ref));self.assertEqual(len(c.captured),1);q=c.captured[0];self.assertEqual(q['before_W'],t_sha(before));self.assertEqual(q['after_W'],t_sha(l.w_projector));cols=torch.where((l.w_projector!=before).any(dim=0))[0].numpy();np.testing.assert_array_equal(q['columns'],cols);np.testing.assert_array_equal(q['delta'],(l.w_projector[:,cols].double()-before[:,cols].double()).numpy());self.assertNotIn(l,_PREDICTIONS);self.assertNotIn(k,_PREDICTIONS)
