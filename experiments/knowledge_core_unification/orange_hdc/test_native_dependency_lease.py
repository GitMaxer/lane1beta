import os,unittest,torch
from test_native_private_dependencies import ActualHistoricalDependency
from test_combined_native_source_tiles import CombinedNative
from native_source_synaptic_bank import digest
from native_private_dependencies import requalify
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ActualLease(unittest.TestCase):
 def test_actual_historical_lease_parity(self):
    h=ActualHistoricalDependency();a=h.make(True,False);b=h.make(True,True);reader=CombinedNative()
    try:
      x=reader.read(a);y=reader.read(b);self.assertTrue(torch.equal(x.view(torch.int32),y.view(torch.int32)))
      self.assertEqual(data_sha256(a[2].export_state_dict()),data_sha256(b[2].export_state_dict()))
      self.assertEqual(data_sha256(a[1].moe_cortex.export_state_dict()),data_sha256(b[1].moe_cortex.export_state_dict()))
      self.assertEqual(data_sha256(export_runtime_tree(a[1].chemistry)),data_sha256(export_runtime_tree(b[1].chemistry)))
      self.assertEqual(digest(a[-1].bank),digest(b[-1].bank));self.assertFalse(b[3].fact_registry._issued)
      b[3].query_registry.revoke(b[5].occurrence_id);self.assertTrue(requalify(b[3],b[-1].dependencies[b[7].source_id]));h.attempt(b,True);self.assertFalse(b[3].fact_registry._issued)
    finally:
      for z in(a,b):z[-1].close();z[3].fact_registry.close()
