import os,sys,time,json
from pathlib import Path
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from source_key_capacity import key
from bent_walsh import make,exact_spectra
from sharded_walsh_memory import conservative_capacity

def run(seed,f):
 d=4096;v=50257;r=np.random.default_rng(seed);a=WalshBook(seed,d,v);b,manifest=make(seed,d,v);flat=exact_spectra(b);books={'random':a,'bent':b};geom={k:dict(**z.cross_geometry(),conditional_cap=conservative_capacity(z))for k,z in books.items()};rows=[];exact=0
 for k,z in books.items():
  for _ in range(4):
   t=r.integers(-32768,32768,d,dtype=np.int16);q=f.scores(z,t);np.testing.assert_array_equal(q,z.scores(t));ids=r.choice(v,128,replace=False);np.testing.assert_array_equal(q[ids],z.rows(ids).astype(np.int64)@t.astype(np.int64));exact+=v
 for m in(64,128,256,512,1024):
  paths=[(i//16,i%16,seed)for i in range(m)]
  for source in('whole','correlated'):
   keys=np.stack([key(seed,x,d,source)for x in paths])
   for noise in(0,81):
    stats={k:[0,0,0,0.]for k in books}
    for trial in range(4):
     values=r.integers(0,v,m);ids=r.choice(m,32,replace=False);qkeys=keys[ids].copy()
     if noise:
      for q in qkeys:q[r.choice(d,noise,replace=False)]*=-1
     for k,z in books.items():
      trace=np.sum(keys*z.rows(values),axis=0,dtype=np.int32);ss=stats[k]
      for i,q in zip(ids,qkeys):
       t=time.perf_counter();scores=f.scores(z,q*trace);ss[3]+=time.perf_counter()-t;target=int(scores[values[i]]);scores[values[i]]=-2**31;gap=target-int(scores.max());ss[0]+=gap<=0;ss[1]+=gap==0;ss[2]+=1
    for k,ss in stats.items():rows.append(dict(m=m,source=source,noise=noise,mode=k,errors=int(ss[0]),ties=int(ss[1]),queries=ss[2],seconds=ss[3]))
 return dict(seed=seed,manifest=manifest,flat_cross_coefficients=flat,geometry=geom,exact_scores=exact,rows=rows)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[];f=FastWalsh(os.environ['ORANGE_WALSH_BINARY'])
 for seed in(9481,9483,9487,9489):
  out.append(run(seed,f));print(seed,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
