import os,unittest,torch
from test_native_private_dependencies import ActualHistoricalDependency
from guarded_preassembled_native_read import prepare
from native_source_synaptic_bank import digest
from native_private_dependencies import requalify
from ziwago.cortex.spiking_language import without_prediction_credit
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class CombinedNative(unittest.TestCase):
 def read(self,x):
    helper,c,l,b,q,cue,ctx,q2,a,v,r=x;s,p,selected=helper.selected(c,b,q2,a,v)
    try:
      with r.scope(),b.scope(q2.source_id)as call:
        s.bind_selected(c,p,selected);call.proposal=p;call.selected=selected;out=c._prepare_language_sequence(selected)
        with without_prediction_credit(l):return l.predict(out,l.token_ids)
    finally:s.close()
 def test_full_historical_gate_and_actual_preassembled(self):
    h=ActualHistoricalDependency();a=h.make(True);b=h.make(True);r=b[-1];r.packed_reads=True;r.native_tiles=prepare(r.bank,b[4].cue.literal)
    try:
      x=self.read(a);y=self.read(b);self.assertTrue(torch.equal(x.view(torch.int32),y.view(torch.int32)))
      self.assertEqual(data_sha256(a[2].export_state_dict()),data_sha256(b[2].export_state_dict()))
      self.assertEqual(data_sha256(a[1].moe_cortex.export_state_dict()),data_sha256(b[1].moe_cortex.export_state_dict()))
      self.assertEqual(data_sha256(export_runtime_tree(a[1].chemistry)),data_sha256(export_runtime_tree(b[1].chemistry)))
      self.assertEqual(digest(a[-1].bank),digest(b[-1].bank));self.assertEqual(a[-1].dependency_pin,b[-1].dependency_pin);self.assertEqual(len(r.packed_trace),1)
      b[3].query_registry.revoke(b[5].occurrence_id);self.assertTrue(requalify(b[3],r.dependencies[b[7].source_id]));h.attempt(b,True);self.assertEqual(len(r.packed_trace),1)
    finally:
      for z in(a,b):z[-1].close();z[3].fact_registry.close()
