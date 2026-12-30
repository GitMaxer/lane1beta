import sys,json,time
from pathlib import Path
import numpy as np
from factorized_bipolar import FactorizedBipolar
from factorized_collision import canonical,scores

def run(seed,sh):
 s=FactorizedBipolar(seed,sh,50257);r=np.random.default_rng(seed);a=canonical(s);rows=[];t=time.perf_counter()
 for idx0 in r.choice(s.vocab,32,replace=False):
  idx=int(idx0);z=scores(s,idx);assert z[idx]==s.D;z[idx]=0;ix=int(np.abs(z).argmax());sim=z.astype(np.float64)/s.D
  # Check exact physical component rotation invariance with expanded tensor on nearest rival and random competitor.
  x=(idx,17,3);v=s.binding(x,idx).astype(np.int32)
  for j in (ix,int(r.integers(s.vocab))):
   if j!=idx:assert int(np.sum(v*s.binding(x,j)))==int(z[j])
  rows.append(dict(idx=idx,max_abs=float(np.max(np.abs(sim))),max_pos=float(np.max(sim)),above=[int((np.abs(sim)>q).sum())for q in(.1,.2,.3)],nearest=ix))
 return dict(seed=seed,shape=sh,book_bytes=s.book_bytes,**a,query_seconds=time.perf_counter()-t,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9201,9203,9207,9209):
  for sh in((4096,),(64,64),(16,16,16)):
   rows.append(run(seed,sh));print(seed,sh,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
