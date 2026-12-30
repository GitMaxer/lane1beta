import json,time,sys
from pathlib import Path
import numpy as np
from sparse_block_bundle import SparseBlockBundle
from priority_peeling import priority_peel
from incremental_sbc import incremental_peel
from active_sbc import active_peel
from benchmark_shard import make_key

def run(seed,m,b,noise,binary,original_binary):
 r=np.random.default_rng(seed);s=SparseBlockBundle(seed,b,64,128);truth={make_key(i):int(p)for i,p in enumerate(r.integers(0,128,m))}
 for k,p in truth.items():s.insert(k,0,p)
 if noise:s.bundles[0]=s.bundles[0].astype(np.int32)+r.integers(-2,3,s.d,dtype=np.int32)
 rows=[]
 for mode in('all','priority'):
  methods={'reference':lambda:priority_peel(s,mode),'old_incremental':lambda:incremental_peel(s,mode,original_binary),'active64':lambda:active_peel(s,mode,binary,np.int64),'active32':lambda:active_peel(s,mode,binary,np.int32)};z={};dt={}
  for k,fn in methods.items():t=time.perf_counter();z[k]=fn();dt[k]=time.perf_counter()-t
  ref=z['reference'];assert all(all(ref[k]==v[k]for k in('epoch','verified','unresolved','proof_tests','reports'))for v in z.values())and all(truth[k]==p for k,p in ref['verified'].items())
  rows.append(dict(mode=mode,verified=len(ref['verified']),tests=ref['proof_tests'],methods={k:dict(seconds=dt[k],score_rows=v['score_rows'],matrix_posting_bytes=v.get('matrix_posting_bytes',0),incremental_rows=v.get('incremental_rows',0))for k,v in z.items()}))
 return dict(seed=seed,m=m,blocks=b,noise=noise,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);binary=Path(sys.argv[2]);old=Path(sys.argv[3]);rows=[]
 for seed in(9071,9073,9077,9079):
  for m in(512,1024):
   for b in(16,32):
    for noise in(False,True):
     r=run(seed,m,b,noise,binary,old);rows.append(r);print(seed,m,b,noise,[round(z['methods']['reference']['seconds']/z['methods']['active32']['seconds'],2)for z in r['rows']],flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
