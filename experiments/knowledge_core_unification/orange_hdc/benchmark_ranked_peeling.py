import json,time,sys
from pathlib import Path
import numpy as np
from versioned_bundle import VersionedBundle
from sparse_block_bundle import SparseBlockBundle
from batch_peeling import peel_batch
from ranked_peeling import ranked_peel,MODES
from benchmark_shard import make_key

def run(seed,m,mode,noise):
 r=np.random.default_rng(seed);s=VersionedBundle(seed,1024,128)if mode=='MAP1024'else SparseBlockBundle(seed,16 if mode=='SBC16x64'else 32,64,128);truth={make_key(i):int(p)for i,p in enumerate(r.integers(0,128,m))}
 for k,p in truth.items():s.insert(k,0,p)
 if noise:s.bundles[0]=s.bundles[0].astype(np.int32)+r.integers(-2,3,s.d,dtype=np.int32)
 t=time.perf_counter();a=peel_batch(s);baseline=time.perf_counter()-t
 rows=[dict(mode='old_top1',verified=len(a['verified']),tests=sum(sum(rr['remaining']+rr['new_verified']for rr in z['rounds'])for z in a['reports']),rounds=sum(len(z['rounds'])for z in a['reports']),seconds=baseline)]
 for p in MODES:
  t=time.perf_counter();z=ranked_peel(s,p);elapsed=time.perf_counter()-t;assert all(truth[k]==v for k,v in z['verified'].items());rows.append(dict(mode=p,verified=len(z['verified']),tests=z['proof_tests'],rounds=sum(len(k['rounds'])for k in z['reports']),seconds=elapsed))
 return dict(seed=seed,m=m,encoding=mode,noise=noise,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9041,9043,9047,9049):
  for m in(256,512,1024):
   for mode in('MAP1024','SBC16x64','SBC32x64'):
    for noise in(False,True):
     r=run(seed,m,mode,noise);rows.append(r);print(seed,m,mode,noise,[z['verified']for z in r['rows']],flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
