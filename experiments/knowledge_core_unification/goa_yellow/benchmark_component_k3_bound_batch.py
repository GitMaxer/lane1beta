import argparse,json
from pathlib import Path
from .benchmark_adaptive_graph_batch import SIZES,CAP,pack,exact_k3
from .component_k3_fixtures import make,FAMILIES
from .component_k3_bound_batch import *
from .qualified_graph_batch import OBJECTIVES,read_graph_batch
from .seeded_graph_batch import read_seeded_graph_batch
from .post_clique_k3_bound_batch import read_post_clique_bound_batch
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read
from .operators import CompatibilityGraph
from .cardinality_topology import cardinality_compatibility_witness
SEEDS=(317101,317109,317131,317139)
def collect(seed):
 h,classify,Q,B,extract,verify=load_actual();binding=bind_hkb_read(h.read);rows=[]
 for n in SIZES:
  for fam in FAMILIES:
   w,v,eb=make(h,Q,B,extract,n,fam,seed);q=Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
   p=classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2);assert p.complete;g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden)
   t=cardinality_compatibility_witness(w,v,eb,owner='owner',total_budget=CAP,mode='cardinality_direct');assert t.ok and t.independently_optimal;truth=t.cardinality
   kp=exact_k3(g)if n==8 else None
   if n==8:assert truth==max(mask.bit_count()for mask in range(1<<n) if all((g.rows[i]&mask).bit_count()>=mask.bit_count()-1 for i in range(n)if mask>>i&1))
   # Independent oracle component inventory: separate Python set traversal.
   pending=set(range(n));sizes=[]
   while pending:
    a=pending.pop();todo=[a];size=1
    while todo:
     i=todo.pop();added={j for j in pending if g.rows[i]>>j&1};todo.extend(added);pending-=added;size+=len(added)
    sizes.append(size)
   for cap in (600*n,900*n,CAP):
    for im in ('direct_cover','disjoint_cover'):
     task=GraphBatchTask(q,OBJECTIVES,50,M,im)
     sx=read_seeded_graph_batch(binding,w,task,extraction_budget=eb,total_budget=cap,mode='upper_first');sr=pack(sx.batch,g,truth,kp)
     px=read_post_clique_bound_batch(binding,w,task,extraction_budget=eb,total_budget=cap);pr=pack(px.batch,g,truth,kp)
     z=read_component_k3_batch(binding,w,task,extraction_budget=eb,total_budget=cap);r=pack(z.batch,g,truth,kp)
     assert z.batch.maximum==px.batch.maximum==sx.batch.maximum
     if px.batch.interval:
      assert z.batch.interval and z.batch.interval.lower==px.batch.interval.lower and z.batch.interval.U<=px.batch.interval.U
     if z.used_component:
      u=z.batch.interval.upper;assert px.batch.interval and u.upper<px.batch.interval.U
      assert sorted(p.bit_count()for p in u.parts)==sorted(sizes)
     r.update(component=z.used_component,reason=z.reason,count=z.component_count,component_work=z.component_work)
     rows.append(dict(seed=seed,n=n,family=fam,cap=cap,interval_method=im,truth=truth,k3=kp,world=w.version,scope=w.scope_versions['C'],components=sorted(sizes),seeded=sr,post=pr,component=r))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',required=True);a=p.parse_args()
 x=collect(a.seed);Path(a.out).write_text(json.dumps(x,separators=(',',':'),sort_keys=True));print(a.seed,len(x),flush=True)
