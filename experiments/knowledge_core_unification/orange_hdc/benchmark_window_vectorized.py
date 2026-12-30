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
 assert tuple(sorted(H.episodes_vsa))==tuple(range(16,n+16));windows={};opens={}
 for name,build,val in(('scalar_bitmap',True,'scalar'),('vector_bitmap',True,'vectorized'),('scalar_scan',False,'scalar')):
  t=time.perf_counter();windows[name]=NativeDHTWindow(H,build,val);opens[name]=time.perf_counter()-t
 assert len({w.source_sha for w in windows.values()})==1
 qs=[]
 for j in range(128):
  i=int(rng.integers(16,n+16));v=a[i].copy();noise=(0,2,5,8)[j%4]
  for k in range(4):
   p=rng.choice(16,noise,replace=False);v[k,p]=(v[k,p]+rng.integers(1,64,noise))%64
  qs.append(tuple(tuple(map(int,c))for c in v))
 rows=[]
 for count in(8,32,128):
  q=tuple(qs[:count]);z={}
  for name in (list(windows)if count!=32 else list(reversed(windows))):z[name]=windows[name].query(H,q,mode='scan'if name.endswith('scan')else'bitmap')
  assert all(r.rows==z['scalar_scan'].rows and r.receipts==z['scalar_scan'].receipts for r in z.values())
  rows.append(dict(queries=count,methods={name:dict(validation_s=r.validation_seconds,scoring_s=r.scoring_seconds)for name,r in z.items()}))
 H.store_composite_episode(list(qs[0]),.25)
 for w in windows.values():
  try:w.query(H,(qs[0],),mode='bitmap'if w.bitmap is not None else'scan');raise AssertionError('stale accepted')
  except ValueError:pass
 return dict(seed=seed,n=n,mode=mode,open_s=opens,stale_refusals=len(windows),rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9021,9023,9027,9029):
  for n in(256,2048,9600):
   for mode in('iid','clustered'):
    r=run(seed,n,mode);rows.append(r);print(seed,n,mode,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
