import sys,json,time,math,hashlib
from pathlib import Path
import numpy as np
from map_capacity import distances,admission,target_bounds
from source_key_capacity import key,commitment,Memory

def run(seed,d):
 rng=np.random.default_rng(seed+d);v=128;book=rng.integers(0,2,(v,d),dtype=np.int8)*2-1;h=distances(book);bookf=book.astype(np.float32);out=[]
 for f in(0,d//50):
  load=admission(h,f)
  for m in(load,2*load):
   # Grid with repeated typed fields; partial last row is retained.
   width=max(2,math.ceil(math.sqrt(m)));paths=[(i//width,i%width,i//(width*4))for i in range(m)];assert len(set(paths))==m
   ids=np.arange(m);bounds=target_bounds(h,m,f)
   for kind in('whole','product','correlated'):
    keys=np.stack([key(seed,x,d,kind)for x in paths]);corr=keys.astype(np.float32)@keys.astype(np.float32).T/d;np.fill_diagonal(corr,0);rect=[(0,0,0),(0,1,0),(1,0,0),(1,1,0)];parity=np.prod([key(seed,x,d,kind)for x in rect],axis=0);stats=dict(max_abs_key_correlation=float(np.max(abs(corr))),rms_key_correlation=float(np.sqrt((corr**2).sum()/max(1,m*(m-1)))),rectangular_all_positive_fraction=float(np.mean(parity==1)))
    for assignment in('random','repeated','checkerboard'):
     errors=ties=queries=verified=wrong_verified=0;bad_bound=0.;margins=[];t0=time.perf_counter()
     for tr in range(8):
      if assignment=='random':values=rng.integers(0,v,m)
      elif assignment=='repeated':values=np.array([(p[0]+tr)%8 for p in paths])
      else:values=np.array([(p[0]*7+p[1]*3+tr)%v for p in paths])
      # independently permute random query mask; source ID and actual pointer are separate.
      trace=np.sum(keys*book[values],axis=0,dtype=np.int32);ii=rng.choice(m,min(m,32),replace=False);q=keys[ii].copy()
      for qq in q:
       if f:qq[rng.choice(d,f,replace=False)]*=-1
      score=(q.astype(np.float32)*trace.astype(np.float32))@bookf.T;target=values[ii];wins=score.argmax(axis=1);signal=score[np.arange(len(ii)),target].copy();score[np.arange(len(ii)),target]=-np.inf;margin=signal-score.max(axis=1);errors+=np.count_nonzero(margin<=0);ties+=np.count_nonzero(margin==0);queries+=len(ii);bad_bound+=float(bounds[target].sum());margins.extend(map(float,margin))
      for i,w in zip(ii,wins):
       if commitment(paths[i],0,int(w))==commitment(paths[i],0,int(values[i])):verified+=1;wrong_verified+=int(w!=values[i])
     assert wrong_verified==0;out.append(dict(seed=seed,d=d,v=v,f=f,m=m,admission=load,kind=kind,assignment=assignment,queries=queries,errors=int(errors),ties=int(ties),verified=verified,wrong_verified=wrong_verified,mean_conditional_bound=bad_bound/queries,median_margin=float(np.median(margins)),seconds=time.perf_counter()-t0,**stats))
 return out
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[]
 for seed in(9441,9443,9447,9449):
  for d in(512,1024,4096):
   out+=run(seed,d);print(seed,d,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
