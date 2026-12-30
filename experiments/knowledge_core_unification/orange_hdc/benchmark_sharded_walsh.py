import os,sys,time,json
from pathlib import Path
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from sharded_walsh_memory import ShardedWalsh,conservative_capacity

def run(seed,shards,level,f):
 b=WalshBook(seed,4096,50257);cap=conservative_capacity(b);m=int(shards*cap*level);r=np.random.default_rng(seed+shards+m);paths=[(i//128,i%128,(i//4096)%9)for i in range(m)];values=list(map(int,r.integers(0,b.vocab,m)));ids=r.choice(m,min(m,128),replace=False);rows=[]
 for policy,hard in(('first',False),('first',True),('two',False),('two',True)):
  s=ShardedWalsh(b,f,shards,policy,cap if hard else None);t=time.perf_counter();accepted=[s.insert(x,0,v)for x,v in zip(paths,values)];insert=time.perf_counter()-t;before=np.array(s.loads).copy();verified=event=ties=wrong=0;t=time.perf_counter()
  for i in ids:
   x,p=paths[int(i)],values[int(i)];v,seen,tie=s.query(x,0);event+=seen;ties+=bool(tie);verified+=v is not None;wrong+=v is not None and v!=p
  query=time.perf_counter()-t;assert wrong==0
  valid=[i for i,x in enumerate(accepted)if x][:64]
  for i in valid[:32]:s.replace(paths[i],0,values[i],1,(values[i]+1)%b.vocab)
  for i in valid[32:]:s.retract(paths[i],0,values[i],1)
  assert all(s.query(paths[i],0)==(None,False,None)for i in valid)
  assert s.query((2**30,2**30,2**30),0)==(None,False,None);assert sum(s.loads)==len(s.directory)==sum(accepted)-len(valid[32:]);
  rows.append(dict(policy=policy,hard=hard,attempts=m,accepted=sum(accepted),refused=m-sum(accepted),load_max=int(before.max()),load_p95=float(np.quantile(before,.95)),load_min=int(before.min()),queries=len(ids),admitted_queries=event,verified=verified,ties=ties,wrong=wrong,insert_s=insert,query_s=query,stale_refusals=len(valid),counter_bytes=s.counters.nbytes,book_bytes=b.book_bytes,directory_payload_lower_bound=sum(8+4+32 for _ in s.directory),exact_dictionary_pointer_lower_bound=2*len(s.directory)))
 return dict(seed=seed,shards=shards,level=level,conditional_cap=cap,rows=rows)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[];f=FastWalsh(os.environ['ORANGE_WALSH_BINARY'])
 for seed in(9461,9463,9467,9469):
  for shards in(64,128):
   for level in(.8,1.,1.2):
    out.append(run(seed,shards,level,f));print(seed,shards,level,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
