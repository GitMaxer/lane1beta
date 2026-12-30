import json,sys,time
from pathlib import Path
import numpy as np
from factorized_bipolar import FactorizedBipolar,commitment

def run(seed,m,vocab,depth):
 r=np.random.default_rng(seed+depth*10000+vocab);paths=[];seen=set()
 while len(paths)<m:
  x=tuple(map(int,r.choice(256,depth,replace=False)));y=x[::-1]
  if x in seen or y in seen:continue
  seen.update((x,y));paths.extend((x,y))
 vals=[]
 for _ in range(m//2):vals.extend(map(int,r.choice(vocab,2,replace=False)))
 probe=r.choice(m,32,replace=False);systems={str(len(sh)):FactorizedBipolar(seed,sh,vocab)for sh in((4096,),(64,64),(16,16,16))};out={}
 for mode,s in systems.items():
  t=time.perf_counter()
  for x,v in zip(paths,vals):s.insert(x,0,v)
  write_s=time.perf_counter()-t;t=time.perf_counter();rows=[]
  for ii in probe:
   i=int(ii);x=paths[i];v=vals[i];scores=s.scores(x);p=int(scores.argmax());ok=commitment(x,0,p)==s.directory[x].digest;assert not ok or p==v;other=vals[i^1];rival=int(np.max(np.delete(scores,v)));rows.append([int(ok),int(scores[v])-rival,int(scores[v])-int(scores[other]),int(p==other)])
  query_s=time.perf_counter()-t
  out[mode]=dict(verified=sum(x[0]for x in rows),opposite_winner=sum(x[3]for x in rows),mean_margin=float(np.mean([x[1]for x in rows])),mean_opposite_gap=float(np.mean([x[2]for x in rows])),write_s=write_s,query_s=query_s,trace_bytes=s.trace.nbytes,book_bytes=s.book_bytes,rows=rows)
 return dict(seed=seed,m=m,vocab=vocab,depth=depth,systems=out)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9181,9183,9187,9189):
  for m in(64,256,1024):
   for vocab in(16,128):
    for depth in(2,4):
     rows.append(run(seed,m,vocab,depth));print(seed,m,vocab,depth,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
