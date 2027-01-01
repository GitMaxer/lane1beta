import os,unittest,torch
from test_real_source_bank_scope import RealSourceBank
from native_onset_binding import SignedOnset
from local_margin_credit import CreditPolicy
from native_flat_scope import t_sha
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ActualSignedOnset(unittest.TestCase):
 def test_actual_native_physical_credit_and_raw_control(self):
    helper=RealSourceBank();c,l,b,q,cue,ctx=helper.make();p=SignedOnset(l);s,prop,chosen=helper.selected(c,b,q,cue,ctx)
    try:
      with p.scope(),CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(q.source_id,writing=True)as call:
        s.bind_selected(c,prop,chosen);call.proposal=prop;call.selected=chosen;out=c._prepare_language_sequence(chosen)
        before=t_sha(l.w_projector);scores=l.predict(out,l.token_ids);self.assertEqual(scores.numel(),50257);self.assertTrue(l.last_spike_nonzero)
        self.assertEqual(p.counts['changed'],1);self.assertNotEqual(p.rows[0]['raw_transition_sha'],p.rows[0]['signed_transition_sha'])
        self.assertTrue(l.learn(out,102,l.token_ids)['updated']);self.assertNotEqual(t_sha(l.w_projector),before)
        self.assertEqual(p.basis_sha,t_sha(l.mesh_vector_encoder))
    finally:s.close();b.fact_registry.close()
