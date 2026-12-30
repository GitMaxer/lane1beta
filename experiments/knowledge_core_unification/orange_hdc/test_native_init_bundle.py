import os,unittest
from pathlib import Path
import torch
from fast_compact_tdr import E
from native_init_bundle import NativeInitBundle
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class Init(unittest.TestCase):
 def make(self):
  p=Path(os.environ['ORANGE_BPE_ASSETS']);e=E(str(p/'vocab.json'),str(p/'merges.txt'),seed=37);ids=(0,12,40,198,257,1883,2048,5000,50256);b=NativeInitBundle(e,ids);m=SparselyGatedCorticalMoE(n_columns=4,neurons_per_column=128,seed=5);a=CoincidenceLanguageLoop(m,seed=5);z=CoincidenceLanguageLoop(m,seed=5)
  for l in(a,z):l.set_token_code_provider(e.encode_token_id)
  return e,ids,b,a,z
 def test_incremental_and_blockers(self):
  e,ids,b,a,z=self.make()
  try:
   for ss in(ids[:4],ids[3:]):
    a.ensure_tokens(ss);b.apply(z,e,ss);self.assertTrue(torch.equal(a.w_projector,z.w_projector));self.assertEqual(a.token_to_col,z.token_to_col);self.assertEqual(a.token_vsa_initialized_count,z.token_vsa_initialized_count)
    a.w_projector[1,0]+=.125;z.w_projector[1,0]+=.125
   self.assertTrue(torch.equal(a.generator.get_state(),z.generator.get_state()));old=data_sha256(z.w_projector);self.assertEqual(b.apply(z,e,ids),0);self.assertEqual(old,data_sha256(z.w_projector))
   z.freeze_vocab_growth=True
   with self.assertRaises(ValueError):b.apply(z,e,(77,))
   z.freeze_vocab_growth=False;_PREDICTIONS[z]=object()
   try:
    with self.assertRaises(RuntimeError):b.apply(z,e,(77,))
   finally:_PREDICTIONS.pop(z,None)
   e.w_proj[0,0]+=1
   with self.assertRaises(ValueError):b.apply(z,e,(77,))
   self.assertEqual(old,data_sha256(z.w_projector))
  finally:b.close()
