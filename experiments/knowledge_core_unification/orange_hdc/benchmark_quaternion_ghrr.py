import sys,json,time
from pathlib import Path
import numpy as np
from quaternion_ghrr import QuaternionMemory,FHRRMemory,MapByteMemory,proof,mul,conj,norm

def run(seed,m,length):
 r=np.random.default_rng(seed+length);paths=[];seen=set()
 while len(paths)<m:
  if r.random()<.5:x=tuple(map(int,r.integers(0,64,length)))
  else:
   a,b=map(int,r.choice(64,2,replace=False));k=int(r.integers(1,length));x=(a,)*k+(b,)*(length-k)
  y=x[::-1]
  if x==y or x in seen or y in seen:continue
  seen.update((x,y));paths.extend((x,y))
 vals=[]
 for _ in range(m//2):vals.extend(map(int,r.choice(128,2,replace=False)))
 registry={x:proof(x,v)for x,v in zip(paths,vals)};probe=r.choice(m,32,replace=False);systems={'map4096':MapByteMemory(seed,128,4096,np.float32),'map8192i16':MapByteMemory(seed,128,8192,np.int16),'fhrr':FHRRMemory(seed,128),'quaternion32':QuaternionMemory(seed,128,False),'quaternion8':QuaternionMemory(seed,128,True)};out={}
 for mode,s in systems.items():
  t=time.perf_counter()
  for x,v in zip(paths,vals):s.write(x,v)
  write_s=time.perf_counter()-t;t=time.perf_counter();q=[]
  for i0 in probe:
   i=int(i0);x=paths[i];target=vals[i];scores=s.scores(x);p=int(scores.argmax());ok=proof(x,p)==registry[x];assert not ok or p==target;other=vals[i^1];q.append(dict(verified=ok,opposite=p==other,margin=float(scores[target]-np.max(np.delete(scores,target)))))
  out[mode]=dict(verified=sum(x['verified']for x in q),opposite=sum(x['opposite']for x in q),trace_bytes=s.trace.nbytes,book_bytes=s.book_bytes,symbol_cache_bytes=s.cache_bytes,write_s=write_s,query_s=time.perf_counter()-t,rows=q)
 return dict(seed=seed,m=m,length=length,systems=out)
def long(seed):
 out=[]
 for quant in(False,True):
  s=QuaternionMemory(seed,8,quant);u=s.unit(1);a=s.identity.copy();b=s.identity.astype(np.float64);n=s.identity.copy()
  for j in range(1024):
   a=mul(a,u);b=mul(b,u.astype(np.float64));n=mul(n,u)
   if j%16==15:n=norm(n)
   if j+1 in(24,128,1024):
    z=norm(b);out.append(dict(quantized=quant,length=j+1,plain_norm_max=float(np.max(np.abs(np.linalg.norm(a,axis=1)-1))),renorm_norm_max=float(np.max(np.abs(np.linalg.norm(n,axis=1)-1))),plain_vs64_max=float(np.max(np.abs(norm(a)-z))),renorm_vs64_max=float(np.max(np.abs(n-z))),identity_cos=float(n[:,0].mean())))
 return dict(seed=seed,rows=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[];l=[]
 for seed in(9361,9363,9367,9369):
  l.append(long(seed))
  for m in(128,512,1024):
   for length in(4,8):
    r.append(run(seed,m,length));print(seed,m,length,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r,long=l),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r,long=l),indent=2)+'\n')
