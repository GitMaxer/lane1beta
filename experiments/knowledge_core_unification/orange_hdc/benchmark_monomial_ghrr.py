import sys,json,time
from pathlib import Path
import numpy as np
from monomial_ghrr import MatrixMemory,MapMemory,proof,same

def run(seed,m,length):
 r=np.random.default_rng(seed+length);paths=[];seen=set()
 while len(paths)<m:
  if r.random()<.5:
   x=tuple(map(int,r.integers(0,64,length)))
  else:
   a,b=map(int,r.choice(64,2,replace=False));k=int(r.integers(1,length));x=(a,)*k+(b,)*(length-k)
  y=x[::-1]
  if x==y or x in seen or y in seen:continue
  seen.update((x,y));paths.extend((x,y))
 vals=[]
 for _ in range(m//2):vals.extend(map(int,r.choice(128,2,replace=False)))
 registry={x:proof(x,v)for x,v in zip(paths,vals)};probe=r.choice(m,32,replace=False);systems={'map_ordered':MapMemory(seed,128,True),'map_commutative':MapMemory(seed,128,False),**{f'matrix{d}_{mode}':MatrixMemory(seed,d,128,mode=='run')for d in(4,8)for mode in('plain','run')}};out={}
 for mode,s in systems.items():
  t=time.perf_counter()
  for x,v in zip(paths,vals):s.write(x,v)
  write_s=time.perf_counter()-t;t=time.perf_counter();q=[]
  for i0 in probe:
   i=int(i0);x=paths[i];target=vals[i];scores=s.scores(x);p=int(scores.argmax());ok=proof(x,p)==registry[x];assert not ok or p==target;other=vals[i^1];q.append(dict(verified=ok,opposite=p==other,margin=int(scores[target])-int(np.max(np.delete(scores,target)))))
  out[mode]=dict(verified=sum(x['verified']for x in q),opposite=sum(x['opposite']for x in q),trace_bytes=s.trace.nbytes,book_bytes=s.book_bytes,symbol_cache_bytes=s.cache_bytes,write_s=write_s,query_s=time.perf_counter()-t,rows=q)
 return dict(seed=seed,m=m,length=length,systems=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[]
 for seed in(9351,9353,9357,9359):
  for m in(128,512,1024):
   for length in(4,8):
    r.append(run(seed,m,length));print(seed,m,length,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
