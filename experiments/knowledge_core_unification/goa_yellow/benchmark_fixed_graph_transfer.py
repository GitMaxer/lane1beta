"""Fresh independent current fixed-baseline residual K3 theorem transfer."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.goa_yellow.benchmark_adaptive_graph_batch import fixture,FAMILIES,SIZES,CAP,pack,exact_k3
from experiments.knowledge_core_unification.goa_yellow.component_k3_fixtures import make as make_component,FAMILIES as COMPONENT_FAMILIES
from experiments.knowledge_core_unification.goa_yellow.qualified_graph_batch import OBJECTIVES,GraphBatchTask,read_graph_batch
from experiments.knowledge_core_unification.goa_yellow.seeded_graph_batch import read_seeded_graph_batch,M
from experiments.knowledge_core_unification.goa_yellow.post_clique_k3_bound_batch import read_post_clique_bound_batch
from experiments.knowledge_core_unification.goa_yellow.component_k3_bound_batch import read_component_k3_batch
from experiments.knowledge_core_unification.goa_yellow.test_grouped_fact_masks import load_actual
from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
from experiments.knowledge_core_unification.goa_yellow.cardinality_topology import cardinality_compatibility_witness
from benchmark_u16_authored_graph import oracle_graph

SPLITS=((330201,fixture,FAMILIES),(330229,fixture,FAMILIES),(331103,make_component,COMPONENT_FAMILIES),(331137,make_component,COMPONENT_FAMILIES))
def collect(seed):
 h,_,Q,B,extract,_=load_actual();binding=bind_hkb_read(h.read);rows=[];_,maker,families=next(x for x in SPLITS if x[0]==seed)
 for n in SIZES:
  for fam in families:
   w,v,eb=maker(h,Q,B,extract,n,fam,seed);q=Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C']);g=oracle_graph(w,v);assert g.size==n
   truth=cardinality_compatibility_witness(w,v,eb,owner='owner',total_budget=CAP,mode='cardinality_direct');assert truth.ok and truth.independently_optimal;omega=truth.cardinality;kp=exact_k3(g) if n==8 else None
   if n==8:assert omega==max(m.bit_count() for m in range(1<<n) if all((g.rows[i]&m).bit_count()>=m.bit_count()-1 for i in range(n) if m>>i&1))
   for cap in (150*n,600*n,900*n,CAP):
    for im in ('direct_cover','disjoint_cover'):
     task=GraphBatchTask(q,OBJECTIVES,50,M,im);kw=dict(extraction_budget=eb,total_budget=cap)
     fixed=read_graph_batch(binding,w,task,**kw);seeded=read_seeded_graph_batch(binding,w,task,mode='upper_first',**kw).batch
     sp=read_post_clique_bound_batch(binding,w,task,**kw);sc=read_component_k3_batch(binding,w,task,**kw)
     fp=read_post_clique_bound_batch(binding,w,task,baseline='fixed',**kw);fc=read_component_k3_batch(binding,w,task,baseline='fixed',**kw)
     pairs=(('fixed',fixed),('seeded',seeded),('seeded_post',sp.batch),('seeded_component',sc.batch),('fixed_post',fp.batch),('fixed_component',fc.batch));assert all(r.maximum==fixed.maximum for _,r in pairs)
     for old,new in ((fixed,fp.batch),(fp.batch,fc.batch),(seeded,sp.batch),(sp.batch,sc.batch)):
      if old.interval:assert new.interval and new.interval.lower==old.interval.lower and new.interval.U<=old.interval.U
      if old.complete:assert new.complete
     rows.append(dict(seed=seed,n=n,family=fam,world=w.version,scope=w.scope_versions['C'],cap=cap,interval_method=im,omega=omega,exact_k3=kp,arms={name:pack(r,g,omega,kp) for name,r in pairs},used=dict(sp=sp.used_bound,sc=sc.used_component,fp=fp.used_bound,fc=fc.used_component),reasons=dict(sp=sp.reason,sc=sc.reason,fp=fp.reason,fc=fc.reason)))
 return dict(seed=seed,rows=rows,source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),protocol_sha256=sha256(Path(__file__).with_name('FIXED_BASELINE_GRAPH_PROTOCOL.md').read_bytes()).hexdigest(),production_admitted=False)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=[x[0] for x in SPLITS],required=True);p.add_argument('--out',required=True);a=p.parse_args();d=collect(a.seed);Path(a.out).write_text(json.dumps(d,sort_keys=True)+'\n');print(a.seed,len(d['rows']),flush=True)
