import os,sys,json,time
from pathlib import Path
import numpy as np
from banked_bipolar import BankedBipolar
from factorized_lut import PackedLUT
from progressive_bank_read import query,MODES

def run(seed,m,vocab,k):
 r=np.random.default_rng(seed+vocab);s=BankedBipolar(seed,((32,32),)*4,vocab);paths=[];seen=set()
 while len(paths)<m:
  x=tuple(map(int,r.choice(256,4,replace=False)));y=x[::-1]
  if x in seen or y in seen:continue
  seen.update((x,y));paths.extend((x,y))
 vals=[]
 for _ in range(m//2):vals.extend(map(int,r.choice(vocab,2,replace=False)))
 for x,v in zip(paths,vals):s.insert(x,0,v)
 out={m:[]for m in MODES};probe=r.choice(m,32,replace=False)
 for i0 in probe:
  i=int(i0);x=paths[i];truth=vals[i]
  for mode in MODES:
   t=time.perf_counter();q=query(s,x,0,mode,k.scores);dt=time.perf_counter()-t;assert q.pointer is None or q.pointer==truth;out[mode].append(dict(verified=q.pointer is not None,reads=q.reads,attempts=q.attempts,seconds=dt,stages=q.stages))
 return dict(seed=seed,m=m,vocab=vocab,trace_bytes=s.trace_bytes,book_bytes=s.book_bytes,results=out)
if __name__=='__main__':
 o=Path(sys.argv[1]);k=PackedLUT(os.environ['ORANGE_FB_BINARY']);rows=[]
 for seed in(9221,9223,9227,9229):
  for m in(256,1024,4096):
   for vocab in(128,4096):
    rows.append(run(seed,m,vocab,k));print(seed,m,vocab,flush=True);o.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 o.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
