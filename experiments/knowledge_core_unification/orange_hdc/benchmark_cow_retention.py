import sys,json,time,statistics,copy,tracemalloc,hashlib
from pathlib import Path
import numpy as np
from transactional_retention import TransactionalRetention,full_pin,canonical_value
from cow_retention import CopyOnWriteRetention,stage_cow
from hmce_retention_qualification import CurrentHMCEGroups
from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
from native_dht_window import NativeDHTWindow

def run(seed,cap):
 rng=np.random.default_rng(seed+cap);hs=[SBCVSAShardedHippocampus(shard_capacity=cap,seed=seed)for _ in range(2)];qs=[CurrentHMCEGroups(f'HDC83-{seed}-{cap}',('a','b','c'))for _ in range(2)];ps=[TransactionalRetention(hs[0],qs[0],recent=8,unqualified_cap=4),CopyOnWriteRetention(hs[1],qs[1],recent=8,unqualified_cap=4)];perm=[[],[]];obs=[[],[]];timing=[[],[]];calls=[0,0];query=[];revoked=0;rollbacks=0
 try:
  for i,q in enumerate(qs):
   orig=q.current
   def counted(x,i=i,orig=orig):calls[i]+=1;return orig(x)
   q.current=counted
   for g in range(8):
    a=q.observe(f'a{g}',0,'a',f'entity[T{g}] name[N{g}] giver'.encode());b=q.observe(f'b{g}',0,'b',f'entity[T{g}] name[C{g}] receiver'.encode());obs[i].append(a);perm[i].append(q.qualify(b))
  for j in range(cap+32):
   if j==cap:
    for i,q in enumerate(qs):
     for g in range(2):q.revoke(obs[i][g])
    a=ps[0].refresh();b=ps[1].refresh();assert a==b;revoked=len(a)
   z=[tuple(map(int,x))for x in rng.integers(0,64,(4,16))];sal=float(rng.random());g=int(rng.integers(2 if j>=cap else 0,8));qualified=j%7!=0;ids=[]
   for i,p in enumerate(ps):
    t=time.perf_counter();ids.append(p.store(z,sal,perm[i][g]if qualified else None));timing[i].append(time.perf_counter()-t)
   assert ids[0]==ids[1] and full_pin(hs[0])==full_pin(hs[1])and ps[0].groups==ps[1].groups
   if j%4==0:query.append(tuple(z))
  for i,p in enumerate(ps):
   before=p.verify();root=hs[i].__dict__
   for inj in('after_evict','mid_store','after_insert','before_commit','after_owner_swap'):
    try:p.store(z,.6,perm[i][g],inject=inj);raise AssertionError('injection not refused')
    except (ValueError,TypeError,AttributeError):rollbacks+=1
    assert p.verify()==before and hs[i].__dict__ is root
  ws=[NativeDHTWindow(h,validator='vectorized')for h in hs];a,b=[w.query(h,tuple(query[-64:]))for w,h in zip(ws,hs)];assert a.rows==b.rows and a.receipts==b.receipts
  for w in ws:w.close()
  return dict(seed=seed,capacity=cap,writes=len(timing[0]),exact_state_decisions=len(timing[0]),demoted=revoked,rollbacks=rollbacks,exact_queries=len(query[-64:]),current_calls={'reference':calls[0],'cow':calls[1]},reference_median_s=statistics.median(timing[0]),cow_median_s=statistics.median(timing[1]),reference_total_s=sum(timing[0]),cow_total_s=sum(timing[1]),final_pin=full_pin(hs[0]))
 finally:
  for p in ps:p.close()
  for q in qs:q.close()

def stage_bench(seed,cap):
 h=SBCVSAShardedHippocampus(shard_capacity=cap,seed=seed);r=np.random.default_rng(seed+cap);code=lambda:[tuple(map(int,x))for x in r.integers(0,64,(4,16))]
 for i in range(cap):h.store_composite_episode(code(),salience=float(r.random()),concepts=[f'qualified-group:{i%32}'])
 def pin_any(q):return hashlib.sha256(json.dumps(canonical_value(vars(q)),separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
 pin=pin_any(h);rows=[]
 for repeat in range(3):
  z=code();sa=float(r.random());evict=repeat;group=repeat;arms={};states=[]
  for mode in ('deep','cow'):
   tracemalloc.start();t=time.perf_counter()
   if mode=='deep':s=copy.deepcopy(h);fin=lambda:None
   else:s,fin=stage_cow(h,z,group,evict)
   stage_s=time.perf_counter()-t;t=time.perf_counter();s._evict_episode(evict);s.store_composite_episode(z,salience=sa,concepts=[f'qualified-group:{group}']);fin();mut=time.perf_counter()-t;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();states.append(pin_any(s));arms[mode]=dict(stage_s=stage_s,mutation_s=mut,python_traced_peak_bytes=peak)
   assert pin_any(h)==pin
  assert states[0]==states[1];rows.append(arms)
 return dict(seed=seed,capacity=cap,rows=rows)
if __name__=='__main__':
 p=Path(sys.argv[1]);out=[];stage=[]
 # Stage-only large-capacity panel is faster and independent of expensive full source reference.
 for seed in(9551,9553,9557,9559):
  for cap in(512,4096):
   stage.append(stage_bench(seed,cap));print('stage',seed,cap,flush=True);p.write_text(json.dumps(dict(status='in_progress',stage=stage,rows=out),indent=2)+'\n')
 for seed in(9551,9553,9557,9559):
  for cap in(64,128):
   out.append(run(seed,cap));print('transaction',seed,cap,flush=True);p.write_text(json.dumps(dict(status='in_progress',stage=stage,rows=out),indent=2)+'\n')
 p.write_text(json.dumps(dict(status='complete',stage=stage,rows=out),indent=2)+'\n')
