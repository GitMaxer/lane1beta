import json,time,sys
from pathlib import Path
import numpy as np
from sparse_block_bundle import SparseBlockBundle
from priority_peeling import priority_peel
from incremental_sbc import incremental_peel
from benchmark_shard import make_key

def run(seed,m,b,noise,binary):
 r=np.random.default_rng(seed);s=SparseBlockBundle(seed,b,64,128);truth={make_key(i):int(p)for i,p in enumerate(r.integers(0,128,m))}
 for k,p in truth.items():s.insert(k,0,p)
 if noise:s.bundles[0]=s.bundles[0].astype(np.int32)+r.integers(-2,3,s.d,dtype=np.int32)
 rows=[]
 for mode in('all','priority'):
  t=time.perf_counter();a=priority_peel(s,mode);scalar=time.perf_counter()-t;t=time.perf_counter();z=incremental_peel(s,mode,binary);elapsed=time.perf_counter()-t
  assert all(a[k]==z[k]for k in('epoch','verified','unresolved','proof_tests','reports')) and all(truth[k]==p for k,p in z['verified'].items());rows.append(dict(mode=mode,verified=len(z['verified']),tests=z['proof_tests'],old_score_rows=a['score_rows'],new_score_rows=z['score_rows'],old_s=scalar,new_s=elapsed,incremental_rounds=z['incremental_rounds'],full_rounds=z['full_rounds'],matrix_posting_bytes=z['matrix_posting_bytes']))
 return dict(seed=seed,m=m,blocks=b,noise=noise,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);binary=Path(sys.argv[2]);rows=[]
 for seed in(9061,9063,9067,9069):
  for m in(512,1024):
   for b in(16,32):
    for noise in(False,True):
     r=run(seed,m,b,noise,binary);rows.append(r);print(seed,m,b,noise,[round(z['old_s']/z['new_s'],2)for z in r['rows']],flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
