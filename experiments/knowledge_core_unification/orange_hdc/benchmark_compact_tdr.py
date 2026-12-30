import sys,json,time,random
from pathlib import Path
import numpy as np
import torch
from compact_tdr import TDRWindow,structure_bytes
from ziwago.core.sdr import CompositionalVSABPEEncoder

def run(seed,n,assets):
 torch.manual_seed(seed);e=CompositionalVSABPEEncoder(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed);ids=tuple(range(n));r=np.random.default_rng(seed);w=TDRWindow(e,ids);q=[]
 try:
  for i in range(32):
   t=int(r.integers(n));vec=e.project_token_to_cortex(t);prefix=[int(x)for x in r.integers(0,n,(0,1,6,24)[i%4])];kw=dict(budget=(None,64,3,0)[i%4],pool_c_scores={int(x):float(r.random())for x in r.choice(n,5,replace=False)},reserved_tokens=[int(r.integers(n))],capture_pool_provenance=bool(i%2));
   if i%3==0:kw['target_token']=int(r.integers(n))
   q.append((vec,prefix,kw))
  q=tuple(q);t=time.perf_counter();old=tuple(w.reference.propose(v,p,ids,**kw)for v,p,kw in q);ref_s=time.perf_counter()-t;new,val,scoring=w.query(e,q);assert old==new
  # score-only again to reduce one-time noise; all reports checked.
  t=time.perf_counter();old2=tuple(w.reference.propose(v,p,ids,**kw)for v,p,kw in q);ref2=time.perf_counter()-t;new2,val2,scoring2=w.query(e,q);assert old2==new2==old
  report=dict(seed=seed,n=n,source_sha=w.pin,native_build_s=w.native_build_s,pack_s=w.pack_s,reference_structure_bytes=structure_bytes(w.reference),packed_structure_bytes=w.index._sdr_bits.nbytes+w.index._inverted.nbytes,vsa_bytes=w.index._vsa.numel()*w.index._vsa.element_size(),queries=len(q),exact_all_reports=True,reference_s=[ref_s,ref2],packed_scoring_s=[scoring,scoring2],packed_validation_s=[val,val2]);e.w_proj[0,0]+=1
  try:w.query(e,q);raise AssertionError('stale accepted')
  except ValueError:report['stale_refused']=True
  return report
 finally:w.close()
if __name__=='__main__':
 import os
 o=Path(sys.argv[1]);assets=Path(os.environ['ORANGE_BPE_ASSETS']);rows=[]
 for seed in(9251,9253):
  for n in(2048,16384,50257):
   rows.append(run(seed,n,assets));print(seed,n,flush=True);o.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 o.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
