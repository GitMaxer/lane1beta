import os,unittest
from pathlib import Path
import torch
from fast_compact_tdr import E,FastTDRWindow
from materialized_native_tdr import materialize
from ziwago.cognition.language.tdr import TokenCandidateIndex
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class Materialized(unittest.TestCase):
 def test_native_cache_exact_runtime_format(self):
  p=Path(os.environ['ORANGE_BPE_ASSETS']);e=E(str(p/'vocab.json'),str(p/'merges.txt'),seed=142);ids=(0,12,40,198,257,1883,2048,5000,50256)
  ref=TokenCandidateIndex(e);ref.ensure_vocab(ids);w=FastTDRWindow(e,ids)
  native=materialize(w,e)
  self.assertIs(type(native),TokenCandidateIndex);self.assertIs(native.encoder,e);self.assertEqual(native._sdr_bits,ref._sdr_bits);self.assertEqual(native._inverted,ref._inverted);self.assertEqual(list(native._inverted),list(ref._inverted));self.assertTrue(torch.equal(native._vsa,ref._vsa))
  self.assertEqual(data_sha256(export_runtime_tree({'_tdr_index_cache':native})),data_sha256(export_runtime_tree({'_tdr_index_cache':ref})))
  q=e.project_token_to_cortex(1883);self.assertEqual(native.propose(q,[12,1883],ids,budget=3),ref.propose(q,[12,1883],ids,budget=3));w.close()
