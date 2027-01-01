import sys,json,time,statistics,copy,tracemalloc,hashlib
from pathlib import Path
import numpy as np
from transactional_retention import TransactionalRetention,full_pin,canonical_value
from cow_retention import CopyOnWriteRetention,stage_cow
from binary_cow_retention import BinaryCowRetention
from batched_binary_cow import BatchedBinaryCow
from binary_dht_pin import binary_pin
from hmce_retention_qualification import CurrentHMCEGroups
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from native_dht_window import NativeDHTWindow

def run(seed,cap):
 rng=np.random.default_rng(seed+cap);hs=[SBCVSAShardedHippocampus(shard_capacity=cap,seed=seed)for _ in range(2)];qs=[CurrentHMCEGroups(f'HDC114-{seed}-{cap}',('a','b','c'))for _ in range(2)];ps=[BinaryCowRetention(hs[0],qs[0],recent=8,unqualified_cap=4),BatchedBinaryCow(hs[1],qs[1],recent=8,unqualified_cap=4)];perm=[[],[]];obs=[[],[]];timing=[[],[]];calls=[0,0];query=[];revoked=0;rollbacks=0
 try:
  for i,q in enumerate(qs):
   orig=q.current
   def counted(x,i=i,orig=orig):calls[i]+=1;return orig(x)
   q.current=counted
   for g in range(8):
    a=q.observe(f'a{g}',0,'a',f'entity[T{g}] name[N{g}] giver'.encode());b=q.observe(f'b{g}',0,'b',f'entity[T{g}] name[C{g}] receiver'.encode());obs[i].append(a);perm[i].append(q.qualify(b))
  for j in range(cap+64):
   if j==cap:
    for i,q in enumerate(qs):
     for g in range(2):q.revoke(obs[i][g])
    a=ps[0].refresh();b=ps[1].refresh();assert a==b;revoked=len(a)
   z=[tuple(map(int,x))for x in rng.integers(0,64,(4,16))];sal=float(rng.random());g=int(rng.integers(2 if j>=cap else 0,8));qualified=j%7!=0;ids=[None,None]
   for i in ((0,1)if j%2==0 else(1,0)):
    p=ps[i];t=time.perf_counter();ids[i]=p.store(z,sal,perm[i][g]if qualified else None);timing[i].append(time.perf_counter()-t)
   assert ids[0]==ids[1] and ps[0].pin==ps[1].pin and ps[0].groups==ps[1].groups and ps[0].counters==ps[1].counters
   if j%16==0 or j==cap+63:assert full_pin(hs[0])==full_pin(hs[1])and ps[0].verify()==ps[1].verify()
   if j%4==0:query.append(tuple(z))
  for i,p in enumerate(ps):
   before=p.verify();root=hs[i].__dict__
   for inj in('after_evict','mid_store','after_insert','before_commit','after_owner_swap'):
    try:p.store(z,.6,perm[i][g],inject=inj);raise AssertionError('injection not refused')
    except (ValueError,TypeError,AttributeError):rollbacks+=1
    assert p.verify()==before and hs[i].__dict__ is root
  ws=[NativeDHTWindow(h,validator='vectorized')for h in hs];a,b=[w.query(h,tuple(query[-64:]))for w,h in zip(ws,hs)];assert a.rows==b.rows and a.receipts==b.receipts
  for w in ws:w.close()
  return dict(seed=seed,capacity=cap,writes=len(timing[0]),exact_state_decisions=len(timing[0]),demoted=revoked,rollbacks=rollbacks,exact_queries=len(query[-64:]),current_calls={'binary_cow':calls[0],'batched_cow':calls[1]},binary_cow_median_s=statistics.median(timing[0]),batched_cow_median_s=statistics.median(timing[1]),binary_cow_total_s=sum(timing[0]),batched_cow_total_s=sum(timing[1]),final_json_pin=full_pin(hs[0]),final_binary_pin=binary_pin(hs[1]))
 finally:
  for p in ps:p.close()
  for q in qs:q.close()

if __name__=='__main__':
 p=Path(sys.argv[1]);out=[]
 for seed in(11401,11403):
  for cap in(128,512):
   out.append(run(seed,cap));print(seed,cap,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
