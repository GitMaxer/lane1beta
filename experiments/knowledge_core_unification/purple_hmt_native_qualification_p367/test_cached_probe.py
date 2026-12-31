import json,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from ziwago.core import native_causal_resonance as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.organism import harmonic_native_probe as n
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint
from test_v19_spiking_language import tiny_core
from .cached_probe import run
class Tests(unittest.TestCase):
 def test_actual_four_arm_exact_cache_parity_and_owner_restore(self):
  torch.set_num_threads(1)
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);(p/'vocab.json').write_text(json.dumps({'a':0,'b':1,'c':2,'ab':3}));(p/'merges.txt').write_text('#version: 0.2\na b\n');c=tiny_core();c.vsa_encoder=CompositionalVSABPEEncoder(str(p/'vocab.json'),str(p/'merges.txt'),n_base=3);c._vec64_cache={};c.spiking_language_loop.ensure_tokens([0,1,2]);r=n.capture_receiver(c,a.HarmonicGeometry.fixed(),owner_id='cache-probe',module_to_zone=(0,1)*4);cue=c.vsa_encoder.project_token_to_cortex(1).float();pair=np.array([.001,-.002]);action=h.PlaneAction(r.identity,r.owner,'fixture',c.chemistry.tick,0,0,0,pair,r.maps[0,0]@pair,1.);before=capture_native_checkpoint(c)
   ref=n.run_probe(c,r,action,cue,disposable=True);actual,stats=run(c,r,action,cue,disposable=True)
   self.assertEqual(before,capture_native_checkpoint(c));self.assertEqual(ref.anchor_sha,actual.anchor_sha);self.assertEqual(tuple(x.identity for x in (ref.base,ref.sham,ref.plus,ref.minus)),tuple(x.identity for x in (actual.base,actual.sham,actual.plus,actual.minus)))
   self.assertTrue(all(v>=0 for v in stats.values()))
 def test_non_disposable_rejected(self):
  with self.assertRaisesRegex(ValueError,'disposable'):run(None,None,None,None)
if __name__=='__main__':unittest.main()
