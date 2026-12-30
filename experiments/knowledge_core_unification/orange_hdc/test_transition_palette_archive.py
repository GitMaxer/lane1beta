import unittest,tempfile,os,hashlib,struct
from pathlib import Path
import numpy as np
import torch
from fast_compact_tdr import E,FastTDRWindow
from compact_projector_init import folded_columns
from folded_transition_palette import Palette
from transition_palette_archive import save,load,apply,MAGIC
from native_flat_scope import t_sha
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.cortex.spiking_language import _PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class PaletteArchive(unittest.TestCase):
 def test_actual_native_exact_and_archive_refusals(self):
    a=Path(os.environ['ORANGE_BPE_ASSETS']);e=E(str(a/'vocab.json'),str(a/'merges.txt'),seed=182);ids=(0,12,40,198,257,1883,2048,5000,50256);w=FastTDRWindow(e,ids);r=w.index._sdr_bits;c=np.zeros((len(ids),256),dtype=np.uint8);np.add.at(c,(np.repeat(np.arange(len(ids)),np.diff(r.offset)),(r.data%256).astype(np.int32)),1)
    raw=folded_columns(w,e);full=(raw/raw.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous();w.close();p=Palette.build(c,full[128:384].contiguous())
    with tempfile.TemporaryDirectory()as d:
        path=Path(d)/'archive';expected,_=save(p,e,ids,t_sha(full),path)
        with self.assertRaises((ValueError,RuntimeError)):save(p,e,ids,t_sha(full),path)
        with self.assertRaises((ValueError,RuntimeError)):load(path,e,'0'*64)
        foreign=E(str(a/'vocab.json'),str(a/'merges.txt'),seed=183)
        with self.assertRaises((ValueError,RuntimeError)):load(path,foreign,expected)
        raw=bytearray(path.read_bytes());n=struct.unpack('>I',raw[len(MAGIC):len(MAGIC)+4])[0];raw[len(MAGIC)+4+n:len(MAGIC)+4+n+4]=struct.pack('<i',1);body=bytes(raw[:-32]);h=hashlib.sha256(body).digest();bad=Path(d)/'bad';bad.write_bytes(body+h)
        with self.assertRaises((ValueError,RuntimeError)):load(bad,e,h.hex())
        z=load(path,e,expected);m=SparselyGatedCorticalMoE(n_columns=4,neurons_per_column=128,seed=5);stock=CoincidenceLanguageLoop(m,seed=7);cold=CoincidenceLanguageLoop(m,seed=7)
        for l in(stock,cold):l.set_token_code_provider(e.encode_token_id)
        stock.ensure_tokens(ids);old=cold.w_projector;_PREDICTIONS[cold]=object()
        try:
            with self.assertRaises((ValueError,RuntimeError)):apply(cold,e,z,expected)
        finally:_PREDICTIONS.pop(cold,None)
        self.assertIs(cold.w_projector,old);self.assertEqual(apply(cold,e,z,expected),len(ids));self.assertEqual(data_sha256(stock.export_state_dict()),data_sha256(cold.export_state_dict()))
        with self.assertRaises((ValueError,RuntimeError)):apply(cold,e,z,expected)
        fresh=CoincidenceLanguageLoop(m,seed=7);fresh.set_token_code_provider(e.encode_token_id);z.w[128,0]+=1
        with self.assertRaises((ValueError,RuntimeError)):apply(fresh,e,z,expected)
        self.assertEqual(len(fresh.token_ids),0)
