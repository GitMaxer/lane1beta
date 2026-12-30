import unittest,os
import torch
from test_real_source_bank_scope import RealSourceBank
from native_source_synaptic_bank import NativeSourceSynapticBank,digest
from local_margin_credit import CreditPolicy
from ziwago.cortex.spiking_language import without_prediction_credit,_PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
from native_flat_scope import t_sha
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class PackedSource(unittest.TestCase):
 def train(self,enabled):
    helper=RealSourceBank();c,l,b,q,cue,ctx=helper.make();base=l.w_projector;router=NativeSourceSynapticBank(c,b,q.cue.literal,packed_reads=enabled);s,p,chosen=helper.selected(c,b,q,cue,ctx)
    try:
        with router.scope():
            with CreditPolicy('waterfill',cap=256).scope(l,50256),b.scope(q.source_id,writing=True)as call:
                s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;out=c._prepare_language_sequence(chosen)
                l.predict(out,l.token_ids);self.assertTrue(l.learn(out,102,l.token_ids)['updated'])
    finally:s.close()
    self.assertIs(l.w_projector,base)
    return helper,c,l,b,q,cue,ctx,router
 def read(self,t,revoke=False):
    helper,c,l,b,q,cue,ctx,router=t;base=l.w_projector;s,p,chosen=helper.selected(c,b,q,cue,ctx)
    try:
        with router.scope():
            with b.scope(q.source_id)as call:
                s.bind_selected(c,p,chosen);call.proposal=p;call.selected=chosen;out=c._prepare_language_sequence(chosen)
                if router.packed_reads:self.assertIs(l.w_projector,base)
                else:self.assertIsNot(l.w_projector,base)
                if revoke:
                    b.query_registry.revoke(cue.occurrence_id);before=data_sha256(l.export_state_dict())
                    with self.assertRaises((ValueError,RuntimeError)):
                        with without_prediction_credit(l):l.predict(out,l.token_ids)
                    self.assertEqual(data_sha256(l.export_state_dict()),before);return None
                with without_prediction_credit(l):z=l.predict(out,l.token_ids)
        self.assertIs(l.w_projector,base);self.assertNotIn(l,_PREDICTIONS);return z
    finally:s.close()
 def test_actual_real_source_packed_vs_materialized(self):
    a=self.train(False);b=self.train(True)
    try:
        self.assertEqual(digest(a[-1].bank),digest(b[-1].bank))
        z=self.read(a);y=self.read(b);self.assertTrue(torch.equal(z.view(torch.int32),y.view(torch.int32)))
        self.assertEqual(data_sha256(a[2].export_state_dict()),data_sha256(b[2].export_state_dict()))
        self.assertEqual(data_sha256(a[1].moe_cortex.export_state_dict()),data_sha256(b[1].moe_cortex.export_state_dict()))
        self.assertEqual(data_sha256(export_runtime_tree(a[1].chemistry)),data_sha256(export_runtime_tree(b[1].chemistry)))
        self.assertEqual(digest(a[-1].bank),digest(b[-1].bank));self.assertEqual(len(b[-1].packed_trace),1)
        self.read(b,revoke=True);self.assertEqual(len(b[-1].packed_trace),1)
    finally:
        for t in(a,b):t[-1].close();t[3].fact_registry.close()
