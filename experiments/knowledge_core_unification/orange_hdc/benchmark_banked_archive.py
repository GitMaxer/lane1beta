import sys,json,time,tempfile,hashlib
from pathlib import Path
import numpy as np
from banked_bipolar import BankedBipolar
from banked_archive import save,load,snapshot

def run(seed,m,vocab):
 s=BankedBipolar(seed,((32,32),)*4,vocab);r=np.random.default_rng(seed);paths=[(i,seed,i%31)for i in range(m)];vals=list(map(int,r.integers(0,vocab,m)))
 for x,v in zip(paths,vals):s.insert(x,0,v)
 for i in range(32):s.replace(paths[i],0,vals[i],1,(vals[i]+1)%vocab)
 for i in range(32,64):s.retract(paths[i],0,vals[i],1)
 source=hashlib.sha256(f'fixture-current-source:{seed}:{m}:{vocab}'.encode()).hexdigest()
 with tempfile.TemporaryDirectory(prefix='hdc-bank-archive-')as d:
  p=Path(d)/'source.bin';t=time.perf_counter();a=save(s,source,p);export=time.perf_counter()-t;t=time.perf_counter();q=load(p,a['pin'],source);restore=time.perf_counter()-t;assert s.directory==q.directory and s.tombstones==q.tombstones;exact=0
  for i0 in r.choice(m,16,replace=False):
   x=paths[int(i0)];np.testing.assert_array_equal(s.scores(x),q.scores(x));exact+=vocab
  for i in range(32):
   v=(vals[i]+1)%vocab
   for z in(s,q):z.replace(paths[i],1,v,2,(v+1)%vocab)
  for i in range(32,64):
   for z in(s,q):z.insert(paths[i],2,vals[i])
  assert snapshot(s,source)[1]==snapshot(q,source)[1];assert all(q.verified(paths[i],0)is None for i in range(64));return dict(seed=seed,m=m,vocab=vocab,**a,export_s=export,restore_s=restore,exact_scores=exact,continuation_exact=True,stale_refusals=64,active_at_export=m-32,tombstones_at_export=32,raw_value_lower_bound=(m-32)*2)
if __name__=='__main__':
 out=Path(sys.argv[1]);r=[]
 for seed in(9401,9403,9407,9409):
  for m in(1024,4096):
   for vocab in(128,4096):
    r.append(run(seed,m,vocab));print(seed,m,vocab,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
