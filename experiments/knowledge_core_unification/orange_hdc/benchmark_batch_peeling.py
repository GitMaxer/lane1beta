import json,time,sys
from pathlib import Path
import numpy as np
from versioned_bundle import VersionedBundle
from sparse_block_bundle import SparseBlockBundle
from verified_peeling import peel
from batch_peeling import peel_batch
from benchmark_shard import make_key

def run(seed,m,mode,noise):
 r=np.random.default_rng(seed);s=VersionedBundle(seed,1024,128)if mode=='MAP1024'else SparseBlockBundle(seed,16 if mode=='SBC16x64'else 32,64,128)
 truth={make_key(i):int(p)for i,p in enumerate(r.integers(0,128,m))}
 for k,p in truth.items():s.insert(k,0,p)
 if noise:
  # Detached perturbed counters; never persisted as new authoritative observations.
  s.bundles[0]=s.bundles[0].astype(np.int32)+r.integers(-2,3,s.d,dtype=np.int32)
 t=time.perf_counter();a=peel(s);scalar=time.perf_counter()-t;t=time.perf_counter();b=peel_batch(s);batch=time.perf_counter()-t
 assert a==b and all(truth[k]==p for k,p in a['verified'].items())
 return dict(seed=seed,m=m,mode=mode,noise=noise,verified=len(a['verified']),scalar_s=scalar,batch_s=batch,rounds=a['reports'][0]['rounds'],batch_score_temporary_estimate=64*1024*4+64*128*4 if mode=='MAP1024'else 2*64*128*s.blocks*4+64*128*8)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9031,9033,9037,9039):
  for m in(128,512,1024):
   for mode in('MAP1024','SBC16x64','SBC32x64'):
    for noise in(False,True):
     r=run(seed,m,mode,noise);rows.append(r);print(seed,m,mode,noise,r['verified'],round(r['scalar_s']/r['batch_s'],2),flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
