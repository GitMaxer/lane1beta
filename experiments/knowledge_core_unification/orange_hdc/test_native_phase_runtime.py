import os,unittest
from test_real_source_bank_scope import RealSourceBank
from native_phase_map import NativePhaseMAP
from local_margin_credit import CreditPolicy
from native_flat_scope import t_sha
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ActualNativePhase(unittest.TestCase):
 def test_actual_source_phase_predict_and_local_credit(self):
    helper=RealSourceBank();c,l,b,q,cue,ctx=helper.make();p=NativePhaseMAP(c,b,'identity_phase');s,prop,chosen=helper.selected(c,b,q,cue,ctx)
    try:
      with p.scope(),CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(q.source_id,writing=True)as call:
        call.pos=0;call.prefix=()
        s.bind_selected(c,prop,chosen);call.proposal=prop;call.selected=chosen
        out=c._prepare_language_sequence(chosen);before=t_sha(l.w_projector);scores=l.predict(out,l.token_ids)
        self.assertEqual(scores.numel(),50257);self.assertTrue(l.last_spike_nonzero);self.assertTrue(l.learn(out,102,l.token_ids)['updated']);self.assertNotEqual(t_sha(l.w_projector),before)
        first=int(scores.argmax());call.pos=1;call.prefix=(first,) # fixture supplies the preceding actual native winner, no expected answer
        out=c._prepare_language_sequence(chosen);before=t_sha(l.w_projector);scores=l.predict(out,l.token_ids)
        self.assertEqual(scores.numel(),50257);self.assertTrue(l.last_spike_nonzero);self.assertTrue(l.learn(out,103,l.token_ids)['updated']);self.assertNotEqual(t_sha(l.w_projector),before)
        a=p.summary[f'{q.source_id}:position0'];z=p.summary[f'{q.source_id}:position1']
        self.assertGreater(a['admitted'],0);self.assertGreater(z['admitted'],0);self.assertEqual(z['applied_position'],1);self.assertNotEqual(a['mask_sha'],z['mask_sha'])
    finally:s.close();b.fact_registry.close()
