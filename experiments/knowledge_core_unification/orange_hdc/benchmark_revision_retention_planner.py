import sys,json,time
from pathlib import Path
import numpy as np
from revision_retention_planner import RevisionRetention
from hmce_retention_qualification import CurrentHMCEGroups
from native_dht_window import NativeDHTWindow,canonical
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed):
 r=np.random.default_rng(seed);K=64;base=r.integers(0,64,(K,4,16));inactive=(32+3*np.arange(16))%64;base[:,1,:]=np.where(r.random((K,16))<.4,base[:,1,:],inactive);out={}
 def code(g,nonce):
  z=base[g].copy();q=np.random.default_rng(seed*10000+nonce);z=np.where(q.random((4,16))<.08,q.integers(0,64,(4,16)),z);return tuple(tuple(map(int,x))for x in z)
 for mode in ('static','current'):
  a=CurrentHMCEGroups(f'HDC52-{seed}',('a','b','c'));h=SBCVSAShardedHippocampus(shard_capacity=128,seed=seed);p=RevisionRetention(h,a,revalidate=mode=='current');old=[];live={};recent=[];obs=[];t=time.perf_counter()
  try:
   for g in range(24):
    x=a.observe(f'a{g}',0,'a',f'entity[T{g}] name[N{g}] giver'.encode());y=a.observe(f'b{g}',0,'b',f'entity[T{g}] name[Alias{g}] receiver'.encode());obs.append((x,y));z=code(g,g);i=p.store(list(z),.75,a.qualify(y));old.append((i,g,z));live[i]=g
   before=canonical(h)[0];w=NativeDHTWindow(h,validator='vectorized');
   for g in range(12):a.revoke(obs[g][0])
   demoted=p.refresh();assert canonical(h)[0]==before;assert w.query(h,(old[0][2],)).rows[0];w.close()
   for i in range(384):
    q=np.random.default_rng(seed*20000+i);g=24+int(q.integers(12));z=code(g,1000+i);channel='a'if i%2==0 else'b';x=a.observe(f'new{i}',0,channel,f'entity[T{g}] name[N{g}] giver'.encode())if i%4!=3 else None;y=a.qualify(x);eid=p.store(list(z),float(q.random()),y)
    if eid is not None:live[eid]=g
    if y is not None:recent.append((eid,g,z))
   recent=recent[-24:];allq=old+recent;w=NativeDHTWindow(h,validator='vectorized');ans=w.query(h,tuple(z for _,_,z in allq));events=[]
   for j,((eid,g,z),hits)in enumerate(zip(allq,ans.rows)):
    got=[int(a0[0])for a0 in hits];events.append(dict(kind='revoked'if j<12 else 'current_rare'if j<24 else'recent',origin_resident=eid in h.episodes_vsa,origin_hit=eid in got,group_hit=any(live[k]==g for k in got)))
   integrity=p.verify();bad=sum(not a.current(q)for q in p.receipts.values());out[mode]=dict(**integrity,demoted_on_revoke=len(demoted),stale_protected=bad,seconds=time.perf_counter()-t,events=events);w.close()
  finally:a.close()
 return dict(seed=seed,results=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[]
 for seed in(9321,9323,9327,9329):
  r.append(run(seed));print(seed,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
