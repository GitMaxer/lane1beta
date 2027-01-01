import sys,json,time,statistics
from pathlib import Path
import numpy as np
from transactional_retention import TransactionalRetention,full_pin,validate
from revision_retention_planner import RevisionRetention
from hmce_retention_qualification import CurrentHMCEGroups
from native_dht_window import NativeDHTWindow
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus

def run(seed,cap):
 rng=np.random.default_rng(seed+cap);owners=[SBCVSAShardedHippocampus(shard_capacity=cap,seed=seed)for _ in range(2)];qs=[CurrentHMCEGroups(f'HDC82-{seed}-{cap}',('a','b','c'))for _ in range(2)];p=[RevisionRetention(owners[0],qs[0],recent=16,unqualified_cap=8),TransactionalRetention(owners[1],qs[1],recent=16,unqualified_cap=8)];perm=[[],[]];obs=[[],[]];timing=[[],[]];qrows=[];matches=0;revoked=0;rejections=0
 try:
  for i,q in enumerate(qs):
   for g in range(16):
    a=q.observe(f'a{g}',0,'a',f'entity[T{g}] name[N{g}] giver'.encode());b=q.observe(f'b{g}',0,'b',f'entity[T{g}] name[M{g}] receiver'.encode());obs[i].append((a,b));perm[i].append(q.qualify(b))
  for j in range(cap+128):
   if j==cap:
    for i,q in enumerate(qs):
     for g in range(4):q.revoke(obs[i][g][0])
    old=[full_pin(h)for h in owners];aa=p[0].refresh();bb=p[1].refresh();assert aa==bb and old==[full_pin(h)for h in owners];revoked=len(aa)
   z=[tuple(map(int,x))for x in rng.integers(0,64,(4,16))];sal=float(rng.random());g=int(rng.integers(4 if j>=cap else 0,16));qualified=j%7!=0;ids=[]
   for i,x in enumerate(p):
    t=time.perf_counter();e=x.store(z,sal,perm[i][g]if qualified else None);timing[i].append(time.perf_counter()-t);ids.append(e)
   assert ids[0]==ids[1] and full_pin(owners[0])==full_pin(owners[1]) and p[0].groups==p[1].groups;matches+=1
   if ids[0]is not None and j%8==0:qrows.append(tuple(z))
  b=p[1].verify();a=p[0].verify();assert all(a[k]==b[k]for k in('residents','protected','stale_historical','demoted_total','demoted_evicted','evictions','refusals','pressure'))
  before=p[1].verify();root=owners[1].__dict__
  for inj in('after_evict','mid_store','after_insert','before_commit','after_owner_swap'):
   try:p[1].store(z,.6,perm[1][g],inject=inj);raise AssertionError('injection not refused')
   except ValueError:rejections+=1
   assert p[1].verify()==before and owners[1].__dict__ is root
  qrows=tuple(qrows[-64:]);windows=[NativeDHTWindow(h,validator='vectorized')for h in owners];a0=windows[0].query(owners[0],qrows);b0=windows[1].query(owners[1],qrows);assert a0.rows==b0.rows and a0.receipts==b0.receipts
  for w in windows:w.close()
  return dict(seed=seed,capacity=cap,writes=len(timing[0]),exact_state_decisions=matches,demoted=revoked,exact_query_receipts=len(qrows),injected_rollbacks=rejections,stock_median_s=statistics.median(timing[0]),strict_median_s=statistics.median(timing[1]),stock_total_s=sum(timing[0]),strict_total_s=sum(timing[1]),final=b)
 finally:
  p[1].close()
  for q in qs:q.close()
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[]
 for seed in(9541,9543,9547,9549):
  for cap in(128,512):
   out.append(run(seed,cap));print(seed,cap,flush=True);p.write_text(json.dumps(dict(status='in_progress',rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',rows=out),indent=2)+'\n')
