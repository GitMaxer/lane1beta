import os,unittest,torch
from test_real_source_bank_scope import RealSourceBank
from native_onset_kernel_contrast import OnsetKernelContrast,MODES
from native_flat_scope import t_sha
from local_margin_credit import CreditPolicy
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ActualOnsetKernelContrast(unittest.TestCase):
 def test_three_same_source_physical_native_credit(self):
    results={}
    for mode in MODES:
      helper=RealSourceBank();c,l,b,q,cue,ctx=helper.make();p=OnsetKernelContrast(l,mode);s,prop,chosen=helper.selected(c,b,q,cue,ctx);w0=t_sha(l.w_projector)
      try:
        with p.scope(),CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(q.source_id,writing=True)as call:
          s.bind_selected(c,prop,chosen);call.proposal=prop;call.selected=chosen;out=c._prepare_language_sequence(chosen)
          scores=l.predict(out,l.token_ids);self.assertEqual(scores.numel(),50257);self.assertTrue(l.last_spike_nonzero)
          self.assertEqual(p.counts['onset'],1);row=p.rows[0];self.assertTrue(row['no_source_or_target_input']);self.assertEqual(row['unsigned_transition'],row['abs_of_signed'])
          self.assertTrue(l.learn(out,102,l.token_ids)['updated']);self.assertNotEqual(t_sha(l.w_projector),w0)
          results[mode]=(row,w0,p.basis_sha)
      finally:s.close();b.fact_registry.close()
    r,rw,re=results['raw_square'];a,aw,ae=results['absolute_linear'];z,zw,ze=results['signed_linear']
    self.assertEqual(rw,aw);self.assertEqual(rw,zw);self.assertEqual(re,ae);self.assertEqual(re,ze)
    self.assertEqual(r['raw_feature'],a['raw_feature']);self.assertEqual(r['raw_feature'],z['raw_feature']);self.assertEqual(r['ticks'],a['ticks']);self.assertEqual(r['ticks'],z['ticks'])
    self.assertTrue(r['raw_returned']);self.assertEqual(r['raw_feature'],r['feature']);self.assertEqual(r['raw_transition'],r['applied'])
    self.assertFalse(a['raw_returned']);self.assertEqual(a['applied'],a['unsigned_transition'])
    self.assertFalse(z['raw_returned']);self.assertEqual(z['applied'],z['signed_transition']);self.assertNotEqual(a['applied'],z['applied'])
