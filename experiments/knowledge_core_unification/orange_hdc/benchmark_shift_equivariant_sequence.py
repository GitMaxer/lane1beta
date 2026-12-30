import json,sys,time
from pathlib import Path
import numpy as np
from shift_equivariant_sequence import SequenceSketch,HybridSketch,edit_distances

def run(seed,n):
 r=np.random.default_rng(seed);paths=[];seen=set()
 while len(paths)<n:
  x=tuple(map(int,r.integers(0,64,16)));y=x[::-1]
  if x==y or x in seen or y in seen:continue
  seen.update((x,y));paths.extend((x,y))
 data=np.array(paths,dtype=np.int16);models={'r1':SequenceSketch(seed,1024,64,1),'r3':SequenceSketch(seed,1024,64,3),'r5':SequenceSketch(seed,1024,64,5),'fpe':SequenceSketch(seed,1024,64,1,2),'hybrid':HybridSketch(seed,1024,64)};mat={};build={}
 for k,m in models.items():t=time.perf_counter();mat[k]=m.matrix(data);build[k]=time.perf_counter()-t
 ids=r.choice(n,32,replace=False);queries=[];kinds=('exact','swap','substitute','indel','shift','unrelated')
 for i0 in ids:
  i=int(i0);base=data[i].copy()
  for kind in kinds:
   x=base.copy();origin=0
   if kind=='swap':j=int(r.integers(0,15));x[j],x[j+1]=x[j+1],x[j]
   elif kind=='substitute':p=r.choice(16,2,replace=False);x[p]=(x[p]+r.integers(1,64,2))%64
   elif kind=='indel':j=int(r.integers(16));x=np.delete(x,j);k=int(r.integers(16));x=np.insert(x,k,int(r.integers(64)))
   elif kind=='shift':origin=int(r.choice([-3,-2,2,3]))
   elif kind=='unrelated':x=r.integers(0,64,16,dtype=np.int16)
   queries.append((i,x,origin,kind))
 out={k:[]for k in ('edit','bag','position',*models)}
 for origin_id,q,origin,kind in queries:
  for k in out:
   t=time.perf_counter()
   if k=='edit':z=-edit_distances(data,q)
   elif k=='bag':z=np.array([np.minimum(np.bincount(x,minlength=64),np.bincount(q,minlength=64)).sum()for x in data])
   elif k=='position':z=(data==q).sum(axis=1)
   else:z=models[k].scores(mat[k],q,origin)
   top=np.argsort(-z,kind='stable')[:5];out[k].append(dict(kind=kind,top1=int(top[0])==origin_id,top5=origin_id in top,reverse=int(top[0])==(origin_id^1),maxscore=float(z[top[0]]),seconds=time.perf_counter()-t))
 return dict(seed=seed,n=n,source_bytes=data.nbytes,sketch_bytes=n*1024*8,build_s=build,results=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[]
 for seed in(9371,9373,9377,9379):
  for n in(512,2048):
   r.append(run(seed,n));print(seed,n,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
