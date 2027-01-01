import unittest,tempfile,os
from pathlib import Path
import torch
from fast_compact_tdr import E,FastTDRWindow
from tdr_compile_archive import save
from cold_projector_only import prepare,apply
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE,export_runtime_tree
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class ColdOnly(unittest.TestCase):
 def test_exact_native_and_guard(self):
    p=Path(os.environ['ORANGE_BPE_ASSETS']);e=E(str(p/'vocab.json'),str(p/'merges.txt'),seed=166);ids=(0,12,40,198,257,1883,2048,5000,50256);w=FastTDRWindow(e,ids)
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'archive';expected,_=save(w,e,path);w.close();bundle,_=prepare(e,ids,path,expected)
        m=SparselyGatedCorticalMoE(n_columns=4,neurons_per_column=128,seed=5);a=CoincidenceLanguageLoop(m,seed=7);z=CoincidenceLanguageLoop(m,seed=7)
        for l in(a,z):l.set_token_code_provider(e.encode_token_id)
        a.ensure_tokens(ids);old=z.w_projector;_PREDICTIONS[z]=object()
        try:
            with self.assertRaises(RuntimeError):apply(z,e,bundle)
        finally:_PREDICTIONS.pop(z,None)
        self.assertIs(z.w_projector,old);self.assertEqual(apply(z,e,bundle),len(ids));self.assertTrue(torch.equal(a.w_projector,z.w_projector))
        self.assertEqual(data_sha256(a.export_state_dict()),data_sha256(z.export_state_dict()))
        with self.assertRaises(RuntimeError):apply(z,e,bundle)
        with self.assertRaises((ValueError,RuntimeError)):prepare(e,ids,path,'0'*64)
        bundle.close()
