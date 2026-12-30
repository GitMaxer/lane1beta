import json,time,sys
from pathlib import Path
import numpy as np
from versioned_bundle import VersionedBundle
from sparse_block_bundle import SparseBlockBundle
from priority_peeling import priority_peel
from benchmark_shard import make_key

def run(seed,m,mode,noise):
 r=np.random.default_rng(seed);s=VersionedBundle(seed,1024,128)if mode=='MAP1024'else SparseBlockBundle(seed,16 if mode=='SBC16x64'else 32,64,128);truth={make_key(i):int(p)for i,p in enumerate(r.integers(0,128,m))}
 for k,p in truth.items():s.insert(k,0,p)
 if noise:s.bundles[0]=s.bundles[0].astype(np.int32)+r.integers(-2,3,s.d,dtype=np.int32)
 rows=[]
 for mode0 in('all','priority'):
  t=time.perf_counter();z=priority_peel(s,mode0);elapsed=time.perf_counter()-t;assert all(truth[k]==p for k,p in z['verified'].items());rows.append(dict(mode=mode0,verified=len(z['verified']),tests=z['proof_tests'],score_rows=z['score_rows'],rounds=sum(len(v['rounds'])for v in z['reports']),seconds=elapsed))
 return dict(seed=seed,m=m,encoding=mode,noise=noise,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9051,9053,9057,9059):
  for m in(512,1024):
   for mode in('MAP1024','SBC16x64','SBC32x64'):
    for noise in(False,True):
     r=run(seed,m,mode,noise);rows.append(r);print(seed,m,mode,noise,[z['verified']for z in r['rows']],flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
