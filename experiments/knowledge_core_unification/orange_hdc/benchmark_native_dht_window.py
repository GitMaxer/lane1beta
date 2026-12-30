import json,time,sys
from pathlib import Path
import numpy as np
from native_dht_window import NativeDHTWindow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed,n,mode):
 rng=np.random.default_rng(seed);H=SBCVSAShardedHippocampus(shard_capacity=n,seed=seed);a=rng.integers(0,64,(n+16,4,16));inactive=(32+3*np.arange(16))%64;a[:,1,:]=np.where(rng.random((n+16,16))<.2,a[:,1,:],inactive)
 if mode=='clustered':
  base=rng.integers(0,64,(16,4,16));base[:,1,:]=np.where(rng.random((16,16))<.4,base[:,1,:],inactive)
  for i in range(len(a)):a[i]=np.where(rng.random((4,16))<.8,base[i%16],a[i])
 for i,v in enumerate(a):H.store_composite_episode([tuple(map(int,c))for c in v],float(rng.uniform(0.,1.)))
 assert tuple(sorted(H.episodes_vsa))==tuple(range(16,n+16));t=time.perf_counter();window=NativeDHTWindow(H);open_s=time.perf_counter()-t
 t=time.perf_counter();scan_window=NativeDHTWindow(H,False);scan_open_s=time.perf_counter()-t;assert scan_window.source_sha==window.source_sha
 qs=[]
 for j in range(128):
  i=int(rng.integers(16,n+16));v=a[i].copy();noise=(0,2,5,8)[j%4]
  for k in range(4):
   p=rng.choice(16,noise,replace=False);v[k,p]=(v[k,p]+rng.integers(1,64,noise))%64
  qs.append(tuple(tuple(map(int,c))for c in v))
 rows=[]
 for count in(8,32,128):
  q=tuple(qs[:count]);a0=window.query(H,q,mode='bitmap');b=scan_window.query(H,q,mode='scan');assert a0.rows==b.rows and a0.receipts==b.receipts and a0.source_sha==b.source_sha
  rows.append(dict(queries=count,bitmap_validation_s=a0.validation_seconds,bitmap_scoring_s=a0.scoring_seconds,scan_validation_s=b.validation_seconds,scan_scoring_s=b.scoring_seconds,exact=True))
 # Actual native write invalidates previously opened history (including exact eviction).
 H.store_composite_episode(list(qs[0]),.25)
 try:window.query(H,(qs[0],));raise AssertionError('stale accepted')
 except ValueError:pass
 return dict(seed=seed,n=n,mode=mode,open_s=open_s,scan_open_s=scan_open_s,initial_validation_s=window.validation_s,stale_refused=True,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(8961,8963,8967,8969):
  for n in(256,2048,9600):
   for mode in('iid','clustered'):
    r=run(seed,n,mode);rows.append(r);print(seed,n,mode,round(r['open_s'],3),[(z['queries'],round((z['scan_scoring_s']+z['scan_validation_s'])/(z['bitmap_scoring_s']+z['bitmap_validation_s']),2))for z in r['rows']],flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
