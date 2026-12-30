import os,unittest
from pathlib import Path
import numpy as np
import torch
from fast_compact_tdr import FastTDRWindow,fast_pin,encoder_pin,E
from ziwago.cognition.language.tdr import TokenCandidateIndex
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class FastTDR(unittest.TestCase):
 def make(self):
  a=Path(os.environ['ORANGE_BPE_ASSETS']);return E(str(a/'vocab.json'),str(a/'merges.txt'),seed=31)
 def test_exact_native_and_corrupt(self):
  e=self.make();ids=(0,12,40,198,257,1883,2048,5000,50256);w=FastTDRWindow(e,ids);ref=TokenCandidateIndex(e);ref.ensure_vocab(ids);self.assertTrue(torch.equal(w.index._vsa,ref._vsa));q=e.project_token_to_cortex(1883);queries=((q,[12,1883],{'budget':3,'target_token':5000,'pool_c_scores':{40:.7},'reserved_tokens':[0]}),)
  got,_,_=w.query(e,queries);self.assertEqual(got[0],ref.propose(q,[12,1883],ids,**queries[0][2]));a=w.index._sdr_bits.data;a.setflags(write=True);a[0]^=1;a.setflags(write=False)
  with self.assertRaises(ValueError):w.query(e,queries)
 def test_all_mutation_fields(self):
  e=self.make();orig=fast_pin(e);old=encoder_pin(e)
  for obj,name in ((e,'base_active_bins'),(e,'w_proj'),(e,'module_offsets'),(e.hashed_sdr,'micro_weights'),(e.hashed_sdr,'hash_primes'),(e.hashed_sdr,'window_arange')):
   t=getattr(obj,name);v=t.reshape(-1)[0].clone();t.reshape(-1)[0]+=1;self.assertNotEqual(fast_pin(e),orig);self.assertNotEqual(encoder_pin(e),old);t.reshape(-1)[0]=v;self.assertEqual(fast_pin(e),orig)
  for name in ('vocab','id_to_token','bpe_children','bpe_ranks'):
   m=getattr(e,name);k=next(iter(m));v=m.pop(k);self.assertNotEqual(fast_pin(e),orig);self.assertNotEqual(encoder_pin(e),old);m[k]=v;self.assertEqual(fast_pin(e),orig)
  e.extra=1
  with self.assertRaises(ValueError):fast_pin(e)
