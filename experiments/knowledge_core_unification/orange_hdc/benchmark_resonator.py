import json,time,sys
from pathlib import Path
import numpy as np
from bounded_resonator import MODES,solve,commitment

def run(seed,d,f,n,noise):
 rng=np.random.default_rng(seed+1000*d+100*f+n);rows=[]
 for trial in range(4):
  books=[rng.choice([-1.,1.],size=(n,d)).astype(np.float32)for _ in range(f)];domains=[tuple(map(int,rng.permutation(n)[:n//2]))for _ in range(f)];truth=tuple(int(rng.choice(dom))for dom in domains);q=np.prod([b[i]for b,i in zip(books,truth)],axis=0);flips=rng.random(d)<noise;q[flips]*=-1;proof=commitment(truth)
  for condition,a in(('full',[tuple(range(n))]*f),('source_half',domains)):
   for mode in MODES:
    t=time.perf_counter();r=solve(q,books,a,proof,mode,seed+trial);elapsed=time.perf_counter()-t
    assert r['candidate']is None or r['candidate']==truth
    rows.append(dict(trial=trial,condition=condition,mode=mode,verified=r['status']=='verified',raw_true=r['best_raw']==truth,score=r['best_score'],sweeps=r['sweeps'],codeword_scores=r['logical_scores'],repeats=r['repeats'],seconds=elapsed))
  if trial==0:
   for mode in MODES:
    assert solve(q,books,domains,None,mode,seed)['candidate']is None
    assert solve(q,books,domains,commitment(tuple([n]*f)),mode,seed)['candidate']is None
 return dict(seed=seed,d=d,f=f,n=n,noise=noise,rows=rows)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(8991,8993,8997,8999):
  for d in(512,1024):
   for f in(3,4):
    for n in(16,32):
     for noise in(0,.1):
      r=run(seed,d,f,n,noise);rows.append(r);print(seed,d,f,n,noise, sum(z['verified']for z in r['rows']),flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
