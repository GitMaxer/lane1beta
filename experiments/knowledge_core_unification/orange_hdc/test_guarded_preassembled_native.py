import os,unittest,torch,time
from test_real_packed_source_bank import PackedSource
from test_real_source_bank_scope import RealSourceBank
from native_source_synaptic_bank import NativeSourceSynapticBank,digest
from local_margin_credit import CreditPolicy
from guarded_preassembled_native_read import prepare
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class NativePreassembled(unittest.TestCase):
 def train(self,enabled):
    helper=RealSourceBank();c,l,b,q,cue,ctx=helper.make()
    # Explicit bounded experimental initial geometry on real physical fixture; not a full native source boot.
    l.w_projector[:128].zero_();l.w_projector[384:].zero_();base=l.w_projector
    router=NativeSourceSynapticBank(c,b,q.cue.literal,packed_reads=enabled);s,p,chosen=helper.selected(c,b,q,cue,ctx)
    try:
      with router.scope():
        with CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(q.source_id,writing=True)as call:
          s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;out=c._prepare_language_sequence(chosen)
          l.predict(out,l.token_ids);self.assertTrue(l.learn(out,102,l.token_ids)['updated'])
    finally:s.close()
    self.assertIs(l.w_projector,base)
    if enabled:
      t=time.perf_counter();router.native_tiles=prepare(router.bank,q.cue.literal);router.tile_prepare_seconds=time.perf_counter()-t
    return helper,c,l,b,q,cue,ctx,router
 def test_actual_real_source_no_dense_call_and_revocation(self):
    a=self.train(False);b=self.train(True)
    try:
      reader=PackedSource();z=reader.read(a);y=reader.read(b)
      self.assertTrue(torch.equal(z.view(torch.int32),y.view(torch.int32)))
      self.assertEqual(data_sha256(a[2].export_state_dict()),data_sha256(b[2].export_state_dict()))
      self.assertEqual(data_sha256(a[1].moe_cortex.export_state_dict()),data_sha256(b[1].moe_cortex.export_state_dict()))
      self.assertEqual(data_sha256(export_runtime_tree(a[1].chemistry)),data_sha256(export_runtime_tree(b[1].chemistry)))
      self.assertEqual(digest(a[-1].bank),digest(b[-1].bank));self.assertTrue(b[-1].packed_trace[-1]['preassembled_dense_call_eliminated'])
      reader.read(b,revoke=True);self.assertEqual(len(b[-1].packed_trace),1)
    finally:
      for t in (a,b):t[-1].close();t[3].fact_registry.close()
