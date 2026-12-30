import sys,json,time
from pathlib import Path
import numpy as np
from map_capacity import distances,target_bounds,admission

def run(seed,d):
 r=np.random.default_rng(seed+d);v=128;book=(2*r.integers(0,2,(v,d),dtype=np.int8)-1);h=distances(book);bookf=book.astype(np.float32);rows=[]
 for f in(0,d//50):
  limit=admission(h,f);hoeff=admission(h,f,mode='hoeffding');assert limit>0
  for m in sorted(set((max(1,limit//2),limit,limit*2))):
   bound=target_bounds(h,m,f);hb=target_bounds(h,m,f,mode='hoeffding')
   for kind in('iid','correlated'):
    errors=ties=queries=0;conditional_bound=0.;margins=[];t0=time.perf_counter()
    for trial in range(8):
     values=r.integers(0,v,m);keys=(2*r.integers(0,2,(m,d),dtype=np.int8)-1)
     if kind=='correlated':
      common=(2*r.integers(0,2,d,dtype=np.int8)-1);keys=common*np.where(r.random((m,d))<.05,-1,1).astype(np.int8)
     trace=np.sum(keys*book[values],axis=0,dtype=np.int32);ids=r.choice(m,min(m,32),replace=False);q=keys[ids].copy()
     for qq in q:
      if f:qq[r.choice(d,f,replace=False)]*=-1
     score=(q.astype(np.float32)*trace.astype(np.float32))@bookf.T;assert np.max(np.abs(score))<2**24
     target=values[ids];signal=score[np.arange(len(ids)),target].copy();score[np.arange(len(ids)),target]=-np.inf;rival=score.max(axis=1);margin=signal-rival
     errors+=np.count_nonzero(margin<=0);ties+=np.count_nonzero(margin==0);queries+=len(ids);conditional_bound+=float(bound[target].sum());margins.extend(map(float,margin))
    rows.append(dict(seed=seed,d=d,v=v,f=f,m=m,admission=limit,hoeffding_admission=hoeff,kind=kind,queries=queries,errors=int(errors),ties=int(ties),worst_bound=float(bound.max()),mean_target_bound=conditional_bound/queries,worst_hoeffding=float(hb.max()),median_margin=float(np.median(margins)),hmin=int(h[np.triu_indices(v,1)].min()),seconds=time.perf_counter()-t0))
 return rows
if __name__=='__main__':
 p=Path(sys.argv[1]);rows=[]
 for seed in(9411,9413,9417,9419):
  for d in(512,1024,4096):
   rows+=run(seed,d);print(seed,d,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
