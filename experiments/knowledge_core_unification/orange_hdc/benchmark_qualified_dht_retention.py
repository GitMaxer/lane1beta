import sys,json,time
from pathlib import Path
import numpy as np
from qualified_dht_retention import QualifiedRetention
from stratified_dht_retention import Retention
from native_dht_window import NativeDHTWindow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed,workload):
 r=np.random.default_rng(seed);K=2600;base=r.integers(0,64,(K,4,16));inactive=(32+3*np.arange(16))%64;base[:,1,:]=np.where(r.random((K,16))<.4,base[:,1,:],inactive);groups=[];qual=[]
 for i in range(2048):
  if i<128:g=i%32;q=True
  elif workload=='churn'and i>=1024:g=48+i-1024;q=True
  elif workload=='flood'and i>=1024 and r.random()<.8:g=1500+i-1024;q=False
  elif i<1920:g=int(r.integers(32,40)) if r.random()<.98 else int(r.integers(0,32));q=True
  else:g=int(r.integers(32,48));q=True
  groups.append(g);qual.append(q)
 address=[];sal=[]
 for g in groups:
  x=base[g].copy();x=np.where(r.random((4,16))<.1,r.integers(0,64,(4,16)),x);address.append(tuple(tuple(map(int,z))for z in x));sal.append(float(r.random()))
 rare=[groups.index(g)for g in range(32)];recent=[i for i,x in enumerate(qual)if x][-32:];queries=tuple(address[i]for i in rare+recent);out={}
 for mode in ('fifo','stratified','qualified'):
  h=SBCVSAShardedHippocampus(shard_capacity=256,seed=seed);s=QualifiedRetention(h,32,16)if mode=='qualified'else Retention(h,mode,16);t=time.perf_counter();ids=[];live_qual={}
  for x,v,g,q0 in zip(address,sal,groups,qual):
   i=s.store(list(x),v,g,q0)if mode=='qualified'else s.store(list(x),v,g);ids.append(i)
   if i is not None:live_qual[i]=q0
  dt=time.perf_counter()-t;integrity=s.verify();w=NativeDHTWindow(h,validator='vectorized');q=w.query(h,queries);ev=[];live_groups={s.groups[i]for i in h.episodes_vsa if live_qual[i]}
  for i0,hits in zip(rare+recent,q.rows):
   got=[int(z[0])for z in hits];g=groups[i0];ev.append(dict(rare=i0 in rare,group=g,origin=ids[i0],origin_resident=ids[i0]in h.episodes_vsa,group_resident=g in live_groups,origin_hit=ids[i0]in got,group_hit=any(live_qual[j]and s.groups[j]==g for j in got)))
  out[mode]=dict(**integrity,store_s=dt,actual_qualified_groups=len(live_groups),actual_unqualified_resident=sum(not live_qual[i]for i in h.episodes_vsa),events=ev)
  s.store(list(address[-1]),sal[-1],groups[-1],True)if mode=='qualified'else s.store(list(address[-1]),sal[-1],groups[-1]);stale=False
  try:w.query(h,(queries[0],))
  except ValueError:stale=True
  w.close();assert stale;out[mode]['stale_refused']=True
 return dict(seed=seed,workload=workload,results=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[]
 for seed in(9291,9293,9297,9299):
  for workload in('clean','churn','flood'):
   r.append(run(seed,workload));print(seed,workload,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
