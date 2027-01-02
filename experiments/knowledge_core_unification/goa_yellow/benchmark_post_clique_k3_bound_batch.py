import argparse,json
from pathlib import Path
from .benchmark_adaptive_graph_batch import fixture,FAMILIES,SIZES,CAP,pack,exact_k3
from .post_clique_k3_bound_batch import *
from .qualified_graph_batch import OBJECTIVES,read_graph_batch
from .seeded_graph_batch import read_seeded_graph_batch
from .full_vertex_graph_batch import read_full_vertex_graph_batch
from .clique_k3_bound_batch import read_clique_bound_graph_batch
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read
from .operators import CompatibilityGraph
from .cardinality_topology import cardinality_compatibility_witness
SEEDS=(303101,303109,303131,303139)
def collect(seed):
 h,classify,Q,B,extract,verify=load_actual();binding=bind_hkb_read(h.read);rows=[]
 for n in SIZES:
  for fam in FAMILIES:
   w,v,eb=fixture(h,Q,B,extract,n,fam,seed);q=Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
   p=classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2);assert p.complete;g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden)
   t=cardinality_compatibility_witness(w,v,eb,owner='owner',total_budget=CAP,mode='cardinality_direct');assert t.ok and t.independently_optimal;truth=t.cardinality
   kp=exact_k3(g)if n==8 else None
   if n==8:assert truth==max(mask.bit_count()for mask in range(1<<n) if all((g.rows[i]&mask).bit_count()>=mask.bit_count()-1 for i in range(n)if mask>>i&1))
   for cap in (150*n,600*n,900*n,CAP):
    for share in (33,50):
     for im in ('direct_cover','disjoint_cover'):
      task=GraphBatchTask(q,OBJECTIVES,share,M,im)
      raw=read_graph_batch(binding,w,task,extraction_budget=eb,total_budget=cap);a=pack(raw,g,truth,kp)
      sx=read_seeded_graph_batch(binding,w,task,extraction_budget=eb,total_budget=cap,mode='upper_first');sr=pack(sx.batch,g,truth,kp)
      fx=read_full_vertex_graph_batch(binding,w,task,extraction_budget=eb,total_budget=cap,mode='full_exact');fr=pack(fx.batch,g,truth,kp)
      px=read_clique_bound_graph_batch(binding,w,task,extraction_budget=eb,total_budget=cap,mode='combined');pr=pack(px.batch,g,truth,kp)
      z=read_post_clique_bound_batch(binding,w,task,extraction_budget=eb,total_budget=cap);r=pack(z.batch,g,truth,kp)
      assert z.batch.maximum==raw.maximum
      if sx.batch.interval is not None:
       assert z.batch.interval is not None and z.batch.interval.lower==sx.batch.interval.lower and z.batch.interval.U<=sx.batch.interval.U
      if sx.batch.complete:assert z.batch.complete
      if z.used_bound:
       assert z.batch.interval.upper.omega==truth and z.batch.interval.U<=min(n,3*truth)
       if sx.batch.interval:assert z.batch.interval.U<sx.batch.interval.U
      r.update(bound=z.used_bound,reason=z.reason);pr.update(bound=px.used_bound,reason=px.reason)
      rows.append(dict(seed=seed,n=n,family=fam,cap=cap,share=share,interval_method=im,truth=truth,k3=kp,world=w.version,scope=w.scope_versions['C'],fixed=a,seeded=sr,full_exact=fr,combined=pr,post=r))
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',required=True);a=p.parse_args()
 x=collect(a.seed);Path(a.out).write_text(json.dumps(x,separators=(',',':'),sort_keys=True));print(a.seed,len(x),flush=True)
