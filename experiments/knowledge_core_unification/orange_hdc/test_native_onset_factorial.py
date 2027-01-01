import os,unittest
from test_real_source_bank_scope import RealSourceBank
from native_onset_kernel_contrast import OnsetKernelContrast
from local_margin_credit import CreditPolicy
from native_flat_scope import t_sha
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ActualFactorialOnset(unittest.TestCase):
 def test_signed_square_exact_magnitude_native_credit(self):
    helper=RealSourceBank();c,l,b,q,cue,ctx=helper.make();p=OnsetKernelContrast(l,'signed_square');s,prop,chosen=helper.selected(c,b,q,cue,ctx)
    try:
      with p.scope(),CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(q.source_id,writing=True)as call:
        s.bind_selected(c,prop,chosen);call.proposal=prop;call.selected=chosen;out=c._prepare_language_sequence(chosen)
        before=t_sha(l.w_projector);scores=l.predict(out,l.token_ids);self.assertEqual(scores.numel(),50257);self.assertTrue(l.last_spike_nonzero);self.assertEqual(p.counts['onset'],1)
        r=p.rows[0];self.assertEqual(r['abs_of_signed_square'],r['raw_transition']);self.assertEqual(r['applied'],r['signed_square']);self.assertNotEqual(r['applied'],r['raw_transition'])
        self.assertTrue(l.learn(out,102,l.token_ids)['updated']);self.assertNotEqual(t_sha(l.w_projector),before)
    finally:s.close();b.fact_registry.close()
