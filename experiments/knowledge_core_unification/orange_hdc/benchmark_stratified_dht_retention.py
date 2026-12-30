import sys,json,time
from pathlib import Path
import numpy as np
from stratified_dht_retention import Retention,MODES
from native_dht_window import NativeDHTWindow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed):
 r=np.random.default_rng(seed);K=48;base=r.integers(0,64,(K,4,16));inactive=(32+3*np.arange(16))%64;base[:,1,:]=np.where(r.random((K,16))<.4,base[:,1,:],inactive);groups=[]
 for i in range(2048):
  if i<128:g=i%32
  elif i<1920:g=int(r.integers(32,40)) if r.random()<.98 else int(r.integers(0,32))
  else:g=int(r.integers(32,48))
  groups.append(g)
 address=[];sal=[]
 for g in groups:
  x=base[g].copy();x=np.where(r.random((4,16))<.1,r.integers(0,64,(4,16)),x);address.append(tuple(tuple(map(int,z))for z in x));sal.append(float(r.random()))
 # fixed early rare original episodes and final recent episodes; no test query used during insertion.
 rare=[groups.index(g)for g in range(32)];recent=list(range(2048-32,2048));queries=tuple(address[i]for i in rare+recent);out={}
 for mode in MODES:
  h=SBCVSAShardedHippocampus(shard_capacity=256,seed=seed);s=Retention(h,mode,16);t=time.perf_counter();ids=[]
  for x,v,g in zip(address,sal,groups):ids.append(s.store(list(x),v,g))
  dt=time.perf_counter()-t;integrity=s.verify();w=NativeDHTWindow(h,validator='vectorized');q=w.query(h,queries);ev=[]
  for i0,hits in zip(rare+recent,q.rows):
   got=[int(z[0])for z in hits];g=groups[i0];ev.append(dict(rare=i0 in rare,group=g,origin=ids[i0],origin_resident=ids[i0]in h.episodes_vsa,group_resident=g in s.groups.values(),origin_hit=ids[i0]in got,group_hit=any(s.groups[j]==g for j in got)))
  # Any real native write invalidates a prior source window.
  s.store(list(address[-1]),sal[-1],groups[-1]);stale=False
  try:w.query(h,(queries[0],))
  except ValueError:stale=True
  w.close();assert stale;out[mode]=dict(**integrity,store_s=dt,stale_refused=stale,events=ev)
 return dict(seed=seed,capacity=256,stream=2048,results=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[]
 for seed in(9281,9283,9287,9289):
  r.append(run(seed));print(seed,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
