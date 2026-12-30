import json,time,sys
from pathlib import Path
import numpy as np
from addressed_sdm import AddressedSDM
from versioned_bundle import VersionedBundle,code,commitment
from benchmark_shard import make_key

def run(seed,m):
 r=np.random.default_rng(seed);base=VersionedBundle(seed,1024,128,shards=8,route='balanced');systems={k:AddressedSDM(seed,k=k)for k in(1,3,5)};truth={make_key(i):int(p)for i,p in enumerate(r.integers(0,128,m))};t=time.perf_counter()
 for k,p in truth.items():base.insert(k,0,p)
 base_insert=time.perf_counter()-t;insert={}
 for n,s in systems.items():
  t=time.perf_counter()
  for k,p in truth.items():s.insert(k,0,p)
  insert[n]=time.perf_counter()-t
 keys=list(truth);probes=[keys[int(i)]for i in r.choice(m,32,replace=False)];results=[]
 for addr_noise in(0,.1,.25):
  for bind_noise in(0,.1):
   rows=[]
   for k in probes:
    a=systems[1].address(k);a=a.copy();a[r.random(len(a))<addr_noise]*=-1;q=code(seed,k,1024);q=q.copy();q[r.random(len(q))<bind_noise]*=-1
    e=base.directory[k];t=time.perf_counter();score=base.book_float@(base.bundles[e.shard].astype(np.float32)*q);p=int(score.argmax());ok=e.commitment==commitment(k,0,p);rows.append(dict(mode='balanced',verified=ok,overlap=1,seconds=time.perf_counter()-t));assert not ok or p==truth[k]
    for n,s in systems.items():
     for weighted in(False,True):
      t=time.perf_counter();z=s.query(k,0,a,q,weighted);rows.append(dict(mode=f'sdm{n}'+('_weighted'if weighted else ''),verified=z['status']=='verified',overlap=z['overlap'],seconds=time.perf_counter()-t));assert z['candidate'] is None or z['candidate']==truth[k]
   results.append(dict(address_noise=addr_noise,bind_noise=bind_noise,rows=rows))
 return dict(seed=seed,m=m,insert_s={'balanced':base_insert,**{str(k):v for k,v in insert.items()}},counter_bytes=8*1024*4,physical_insertions={'balanced':m,**{str(k):k*m for k in systems}},loads={'balanced':base.loads,**{str(k):s.loads for k,s in systems.items()}},results=results)
if __name__=='__main__':
 out=Path(sys.argv[1]);rows=[]
 for seed in(9141,9143,9147,9149):
  for m in(256,512,1024):
   rows.append(run(seed,m));print(seed,m,flush=True);out.write_text(json.dumps(dict(status='in_progress',rows=rows),indent=2)+'\n')
 out.write_text(json.dumps(dict(status='complete',rows=rows),indent=2)+'\n')
