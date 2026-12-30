import os,tempfile,unittest
from pathlib import Path
import torch
from fast_compact_tdr import E,FastTDRWindow
from tdr_compile_archive import save
from cold_native_boot import prepare,apply_fresh
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE,export_runtime_tree
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cognition.language.tdr import TokenCandidateIndex
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ColdBoot(unittest.TestCase):
 def test_exact_fresh_and_refusals(self):
  p=Path(os.environ['ORANGE_BPE_ASSETS']);e=E(str(p/'vocab.json'),str(p/'merges.txt'),seed=150);ids=(0,12,40,198,257,1883,2048,5000,50256);w=FastTDRWindow(e,ids)
  with tempfile.TemporaryDirectory()as d:
   f=Path(d)/'archive';pin,_=save(w,e,f);w.close();b,c,_=prepare(e,ids,f,pin)
   m=SparselyGatedCorticalMoE(n_columns=4,neurons_per_column=128,seed=5);a=CoincidenceLanguageLoop(m,seed=5);z=CoincidenceLanguageLoop(m,seed=5)
   for l in(a,z):l.set_token_code_provider(e.encode_token_id)
   a.ensure_tokens(ids);old=z.w_projector;_PREDICTIONS[z]=object()
   try:
    with self.assertRaises(RuntimeError):apply_fresh(z,e,b,c)
   finally:_PREDICTIONS.pop(z,None)
   self.assertIs(z.w_projector,old);self.assertEqual(apply_fresh(z,e,b,c),len(ids));self.assertTrue(torch.equal(a.w_projector,z.w_projector))
   ref=TokenCandidateIndex(e);ref.ensure_vocab(ids);self.assertEqual(data_sha256(export_runtime_tree({'cache':ref})),data_sha256(export_runtime_tree({'cache':c})))
   with self.assertRaises(RuntimeError):apply_fresh(z,e,b,c)
   with self.assertRaises((ValueError,RuntimeError)):prepare(e,ids,f,'0'*64)
   b.close()
