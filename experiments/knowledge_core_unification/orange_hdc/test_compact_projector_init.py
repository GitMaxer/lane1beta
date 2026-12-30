import os,unittest
from pathlib import Path
import torch
from fast_compact_tdr import FastTDRWindow,E
from compact_projector_init import folded_columns
from ziwago.cognition.language.role_vsa import token_code_to_projector_column
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class Projector(unittest.TestCase):
 def test_exact_native_and_stale(self):
  p=Path(os.environ['ORANGE_BPE_ASSETS']);e=E(str(p/'vocab.json'),str(p/'merges.txt'),seed=37);ids=(0,12,40,198,257,1883,2048,5000,50256);w=FastTDRWindow(e,ids);a=torch.stack([token_code_to_projector_column(e.encode_token_id(i),516)for i in ids],dim=1);b=folded_columns(w,e);self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(a/a.norm(dim=0,keepdim=True),b/b.norm(dim=0,keepdim=True)));e.base_active_bins[0,0,0]^=1
  with self.assertRaises(ValueError):folded_columns(w,e)
