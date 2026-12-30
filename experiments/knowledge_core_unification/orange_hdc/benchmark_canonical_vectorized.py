import sys,json,time,statistics
from pathlib import Path
import numpy as np
from canonical_vectorized import canonical,canonical_vectorized
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed,n):
 r=np.random.default_rng(seed);h=SBCVSAShardedHippocampus(shard_capacity=n,seed=seed)
 for i in range(n+16):h.store_composite_episode([tuple(map(int,c))for c in r.integers(0,64,(1,2,4,5)[i%4]*16).reshape(-1,16)],float(r.random()))
 baseline=[];vector=[]
 for j in range(5):
  if j%2:
   t=time.perf_counter();b=canonical_vectorized(h);vector.append(time.perf_counter()-t);t=time.perf_counter();a=canonical(h);baseline.append(time.perf_counter()-t)
  else:
   t=time.perf_counter();a=canonical(h);baseline.append(time.perf_counter()-t);t=time.perf_counter();b=canonical_vectorized(h);vector.append(time.perf_counter()-t)
  assert a==b
 return dict(seed=seed,n=n,baseline_s=baseline,vector_s=vector,exact_rows=n*5,vector_code_arrays_bytes=n*4*16*3,sha=a[0])
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9001,9003,9007,9009):
  for n in(256,2048,9600):
   r=run(seed,n);rows.append(r);print(seed,n,round(statistics.median(r['baseline_s'])/statistics.median(r['vector_s']),3),flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
