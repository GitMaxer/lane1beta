import os,sys,time,json,hashlib
from pathlib import Path
import numpy as np
from hadamard_pointer import WalshBook,FastWalsh
from sharded_walsh_memory import ShardedWalsh,conservative_capacity
from shard_rebalance import propose,apply,state_pin

def run(seed,shards,f):
 b=WalshBook(seed,4096,50257);cap=conservative_capacity(b);m=int(.9*cap*shards);r=np.random.default_rng(seed+shards);paths=[(i//128,i%128,i//4096)for i in range(m)];vals=list(map(int,r.integers(0,b.vocab,m)));truth=dict(zip(paths,vals));ids=r.choice(m,128,replace=False);rows={}
 def measure(s):
  verified=0;wrong=0;t=time.perf_counter()
  for i in ids:
   x,p=paths[int(i)],vals[int(i)];v,seen,tie=s.query(x,0);verified+=v is not None;wrong+=v is not None and v!=p
  assert wrong==0;return dict(max=int(s.loads.max()),min=int(s.loads.min()),p95=float(np.quantile(s.loads,.95)),std=float(s.loads.std()),verified=verified,wrong=wrong,queries=len(ids),query_s=time.perf_counter()-t)
 first=ShardedWalsh(b,f,shards,'first');two=ShardedWalsh(b,f,shards,'two')
 for x,v in zip(paths,vals):assert first.insert(x,0,v)and two.insert(x,0,v)
 rows['first']=measure(first);rows['two']=measure(two);p=propose(first);proofs={z.path:(z.revision,truth[z.path])for z in p.moves};anchor=state_pin(first);rejections=0
 if p.moves:
  wrong=dict(proofs);x=next(iter(wrong));wrong[x]=(0,(wrong[x][1]+1)%b.vocab)
  for given,inject in((wrong,False),(proofs,True)):
   try:apply(first,p,given,fail_before_publish=inject);raise AssertionError('invalid move admitted')
   except ValueError:rejections+=1
   assert anchor==state_pin(first)
 t=time.perf_counter();receipt=apply(first,p,proofs);apply_s=time.perf_counter()-t;rows['migrated']=measure(first);expected=np.zeros_like(first.counters,dtype=np.int32)
 # Independent forward source-key byte construction + Walsh parity lookup;
 # do not call store._bind, address(), or book.rows().
 d=b.d;coords=np.arange(d);parity=np.array([i.bit_count()&1 for i in range(d)],dtype=np.int8);masks=np.unpackbits(b.masks,axis=1,bitorder='little',count=d).astype(np.int32)*2-1
 for x,e in first.directory.items():
  val=truth[x];payload=json.dumps(['lane.hdc.source-address.v1','source',seed,list(x),d],separators=(',',':')).encode('ascii');raw=hashlib.shake_256(payload).digest(d//8);key=np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder='little').astype(np.int32)*2-1;word=masks[val//d]*(1-2*parity[(val%d)&coords]);expected[e.shard]+=key*word
 np.testing.assert_array_equal(expected,first.counters);assert first.tomb=={} and all(e.revision==0 for e in first.directory.values());return dict(seed=seed,shards=shards,m=m,cap=cap,receipt=receipt,apply_s=apply_s,rejected=rejections,exact_counter_cells=int(expected.size),rows=rows)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[];f=FastWalsh(os.environ['ORANGE_WALSH_BINARY'])
 for seed in(9471,9473,9477,9479):
  for shards in(32,64):
   out.append(run(seed,shards,f));print(seed,shards,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
