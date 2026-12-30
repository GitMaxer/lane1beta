import json,sys,time
from pathlib import Path
import numpy as np
from osc_recognition import CarvedTensor,OrderedMAP
from rotated_osc import RotatedCarvedTensor,CompactMAP
from benchmark_osc_recognition import proof

def run(seed,m,vocab,depth):
 r=np.random.default_rng(seed+depth*10000+vocab);paths=[];seen=set()
 while len(paths)<m:
  x=tuple(map(int,r.choice(256,depth,replace=False)));y=x[::-1]
  if x in seen or y in seen:continue
  seen.update((x,y));paths.extend((x,y))
 vals=[]
 for _ in range(m//2):vals.extend(map(int,r.choice(vocab,2,replace=False)))
 registry={x:proof(x,v)for x,v in zip(paths,vals)};probe=r.choice(m,32,replace=False)
 systems={'map64':OrderedMAP(seed,4096,vocab),'map32':CompactMAP(seed,4096,vocab,False),'map8':CompactMAP(seed,4096,vocab,True),**{f'osc{p}_{mode}':(CarvedTensor(seed,d,p,vocab,True)if mode=='plain'else RotatedCarvedTensor(seed,d,p,vocab,mode=='carved'))for p,d in ((2,64),(3,16))for mode in('plain','rotated','carved')}};out={};ranks={}
 for mode,s in systems.items():
  t=time.perf_counter()
  for x,v in zip(paths,vals):s.write(x,v)
  write_s=time.perf_counter()-t;t=time.perf_counter();rows=[];rs=[]
  for ii in probe:
   i=int(ii);x=paths[i];v=vals[i];scores=s.scores(x);p=int(scores.argmax());ok=proof(x,p)==registry[x];assert not ok or p==v;other=vals[i^1];rival=float(np.max(np.delete(scores,v)));rows.append([int(ok),float(scores[v]-rival),float(scores[v]-scores[other]),int(p==other)]);rs.append(np.argsort(-scores,kind='stable'))
  query_s=time.perf_counter()-t;ranks[mode]=np.stack(rs)
  out[mode]=dict(verified=sum(x[0]for x in rows),opposite_winner=sum(x[3]for x in rows),mean_margin=float(np.mean([x[1]for x in rows])),mean_opposite_gap=float(np.mean([x[2]for x in rows])),write_s=write_s,query_s=query_s,trace_bytes=s.trace.nbytes,book_bytes=s.fillers.nbytes,rows=rows)
 return dict(seed=seed,m=m,vocab=vocab,depth=depth,systems=out,map32_equal_top1=int(np.sum(ranks['map64'][:,0]==ranks['map32'][:,0])),map8_exact_rank_rows=int(np.sum(np.all(ranks['map32']==ranks['map8'],axis=1))))
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9171,9173,9177,9179):
  for m in(64,256,1024):
   for vocab in(16,128):
    for depth in(2,4):
     rows.append(run(seed,m,vocab,depth));print(seed,m,vocab,depth,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
