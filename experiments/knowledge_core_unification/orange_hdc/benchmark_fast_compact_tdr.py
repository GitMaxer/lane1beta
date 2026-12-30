import os,sys,json,time
from pathlib import Path
import numpy as np
import torch
from fast_compact_tdr import FastTDRWindow,fast_pin,encoder_pin,E
from compact_tdr import structure_bytes
from ziwago.cognition.language.tdr import TokenCandidateIndex

def run(seed,assets):
 e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed);ids=tuple(range(e.vocab_size));r=np.random.default_rng(seed);before=fast_pin(e);t=time.perf_counter();ref=TokenCandidateIndex(e);ref.ensure_vocab(ids);old_build=time.perf_counter()-t;assert before==fast_pin(e);w=FastTDRWindow(e,ids);oldpin=[];newpin=[]
 try:
  assert all(np.array_equal(w.index._sdr_bits[i],x)for i,x in enumerate(ref._sdr_bits));assert all(np.array_equal(w.index._inverted[i],ref._inverted.get(i,()))for i in range(e.n_sdr));assert torch.equal(w.index._vsa,ref._vsa)
  for _ in range(3):
   t=time.perf_counter();encoder_pin(e);oldpin.append(time.perf_counter()-t);t=time.perf_counter();fast_pin(e);newpin.append(time.perf_counter()-t)
  qs=[]
  for i in range(32):
   v=e.project_token_to_cortex(int(r.integers(len(ids))));p=[int(x)for x in r.integers(0,len(ids),(0,1,6,24)[i%4])];kw=dict(budget=(None,64,3,0)[i%4],pool_c_scores={int(x):float(r.random())for x in r.choice(len(ids),5,replace=False)},reserved_tokens=[int(r.integers(len(ids)))],capture_pool_provenance=bool(i%2));
   if i%3==0:kw['target_token']=int(r.integers(len(ids)))
   qs.append((v,p,kw))
  qs=tuple(qs);ref_s=[];val=[];score=[]
  for _ in range(2):
   t=time.perf_counter();old=tuple(ref.propose(v,p,ids,**kw)for v,p,kw in qs);ref_s.append(time.perf_counter()-t);new,a,b=w.query(e,qs);val.append(a);score.append(b);assert old==new
  return dict(seed=seed,n=len(ids),source_sha=w.source,exact_all_rows_postings_vectors=True,exact_all_reports=True,queries=64,native_build_s=old_build,direct_build_s=w.build_s,reference_structure_bytes=structure_bytes(ref),packed_structure_bytes=w.index._sdr_bits.nbytes+w.index._inverted.nbytes,vsa_bytes=w.index._vsa.numel()*w.index._vsa.element_size(),old_pin_s=oldpin,fast_pin_s=newpin,reference_s=ref_s,validation_s=val,packed_scoring_s=score)
 finally:w.close()
if __name__=='__main__':
 assets=Path(os.environ['ORANGE_BPE_ASSETS']);o=Path(sys.argv[1]);r=[]
 for seed in(9261,9263):
  r.append(run(seed,assets));print(seed,flush=True);o.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 o.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
