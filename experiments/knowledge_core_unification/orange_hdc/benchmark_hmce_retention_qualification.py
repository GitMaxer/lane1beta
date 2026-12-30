import sys,json,time
from pathlib import Path
import numpy as np
from hmce_retention_qualification import CurrentHMCEGroups
from qualified_dht_retention import QualifiedRetention
from stratified_dht_retention import Retention
from native_dht_window import NativeDHTWindow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed):
 rng=np.random.default_rng(seed);K=1200;base=rng.integers(0,64,(K,4,16));inactive=(32+3*np.arange(16))%64;base[:,1,:]=np.where(rng.random((K,16))<.4,base[:,1,:],inactive);events=[];rare=[];recent=[]
 for i in range(1024):
  if i<32:g=i//2;channel='a'if i%2==0 else'b';literal=f'Name{g//2}'if i%2==0 else f'Alias{g}';kind='known';
  elif i<512:g=int(rng.integers(16,20));channel='a'if i%2==0 else'b';literal=f'Named{g}';kind='known'
  elif rng.random()<.8:g=100+i;channel='evil'if i%2 else'a';literal=f'Flood{i}';kind='untrusted'if channel=='evil'else'denial'
  else:g=int(rng.integers(16,20));channel='a'if i%2==0 else'b';literal=f'Named{g}';kind='known'
  raw=f'entity[T{g}] name[{literal}] giver'.encode();raw=b'denial: '+raw if kind=='denial'else raw;z=base[g].copy();z=np.where(rng.random((4,16))<.08,rng.integers(0,64,(4,16)),z);codes=tuple(tuple(map(int,x))for x in z);events.append(dict(g=g,kind=kind,channel=channel,raw=raw,codes=codes,sal=float(rng.random())))
  if i<32 and i%2:rare.append(i)
  if kind=='known':recent.append(i)
 recent=recent[-32:];queries=tuple(events[i]['codes']for i in rare+recent);out={}
 for mode in ('fifo','naive','hmce'):
  h=SBCVSAShardedHippocampus(shard_capacity=128,seed=seed);s=QualifiedRetention(h,recent=24,unqualified_cap=8)if mode=='hmce'else Retention(h,'fifo'if mode=='fifo'else'stratified',recent=16);a=CurrentHMCEGroups(f'HDC51-{seed}',('a','b'));ids=[];live={};qual_count=0;refused=0;t=time.perf_counter()
  try:
   for i,x in enumerate(events):
    if mode=='hmce':
     o=a.observe(f's{i}',0,x['channel'],x['raw']);p=a.qualify(o);ok=p is not None and a.current(p);qual_count+=ok;refused+=not ok;g=p.group_id if ok else 0;eid=s.store(list(x['codes']),x['sal'],g,bool(ok))
    else:eid=s.store(list(x['codes']),x['sal'],x['g'])
    ids.append(eid)
    if eid is not None:live[eid]=i
   integrity=s.verify();w=NativeDHTWindow(h,validator='vectorized');q=w.query(h,queries);w.close();rows=[]
   for i,hits in zip(rare+recent,q.rows):
    got=[int(z[0])for z in hits];g=events[i]['g'];rows.append(dict(rare=i in rare,origin_hit=ids[i]in got,group_hit=any(events[live[j]]['kind']=='known'and events[live[j]]['g']==g for j in got)))
   out[mode]=dict(**integrity,qualified=qual_count,not_qualified=refused,seconds=time.perf_counter()-t,untrusted_resident=sum(events[live[j]]['kind']!='known'for j in h.episodes_vsa),rows=rows)
  finally:a.close()
 return dict(seed=seed,capacity=128,stream=1024,results=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[]
 for seed in(9311,9313,9317,9319):
  r.append(run(seed));print(seed,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
