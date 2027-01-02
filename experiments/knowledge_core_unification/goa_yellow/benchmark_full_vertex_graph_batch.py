import argparse,json,random
from pathlib import Path
from .benchmark_adaptive_graph_batch import fixture,pack,exact_k3,CAP
from .full_vertex_graph_batch import *
from .qualified_graph_batch import OBJECTIVES,read_graph_batch
from .seeded_graph_batch import read_seeded_graph_batch
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read
from .operators import CompatibilityGraph
from .cardinality_topology import cardinality_compatibility_witness
SEEDS=(279101,279109,279131,279139)
FAMILIES=('dense_same_subject','duplicate_multisource','same_source_duplicate','one_hard_pair','sparse_multisource','wide_functional','multisource_duplicate_clusters')
SIZES=(8,24,64,128,256)

def make(h,Q,B,extract,n,f,seed):
 if f not in ('same_source_duplicate','one_hard_pair'):return fixture(h,Q,B,extract,n,f,seed)
 rng=random.Random(seed*1000+n)
 if f=='same_source_duplicate':obs=[('hub','r','z','one')for i in range(n)]
 else:obs=[('hub','f','z0','one'),('hub','f','z1','one')]+[('hub','r',f'z{i}','one')for i in range(2,n)]
 roles=(h.Role('f','T','T',True),h.Role('r','T','T',False));entities={x:'T'for a,p,b,s in obs for x in (a,b)}
 rows=list(enumerate(obs));rng.shuffle(rows);w=h.Map(entities,roles,tuple(h.Fact(f'r{i:05d}','C',a,p,b,s)for i,(a,p,b,s)in rows))
 q=Q('owner',w.version,'C',('f','r'),1,subjects=('hub',),expected_scope_version=w.scope_versions['C'])
 eb=B(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=5,max_roles=8,max_lookups=16,max_rows=n,max_role_checks=16)
 v=extract(w,q,eb,owner='owner');assert v.complete and len(v.edges)==n
 return w,v,eb
def collect(seed):
 h,classify,Q,B,extract,verify=load_actual();binding=bind_hkb_read(h.read);rows=[]
 for n in SIZES:
  for fam in FAMILIES:
   w,v,eb=make(h,Q,B,extract,n,fam,seed);q=Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
   p=classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2);assert p.complete;g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden)
   t=cardinality_compatibility_witness(w,v,eb,owner='owner',total_budget=CAP,mode='cardinality_direct');assert t.ok and t.independently_optimal;truth=t.cardinality
   kp=exact_k3(g)if n==8 else n if truth==n else n-1 if fam=='one_hard_pair'else None
   if n==8:assert truth==max(mask.bit_count()for mask in range(1<<n) if all((g.rows[i]&mask).bit_count()>=mask.bit_count()-1 for i in range(n)if mask>>i&1))
   for cap in (150*n,600*n,900*n,CAP):
    for im in ('direct_cover','disjoint_cover'):
     task=GraphBatchTask(q,OBJECTIVES,50,M,im)
     raw=read_graph_batch(binding,w,task,extraction_budget=eb,total_budget=cap);a=pack(raw,g,truth,kp)
     s=read_seeded_graph_batch(binding,w,task,extraction_budget=eb,total_budget=cap,mode='upper_first');sr=pack(s.batch,g,truth,kp)
     row=dict(seed=seed,n=n,family=fam,cap=cap,interval_method=im,truth=truth,k3=kp,world=w.version,scope=w.scope_versions['C'],fixed=a,seeded=sr)
     for mode in ('full_exact','mapped_trivial')+(('allocated_control',)if im=='direct_cover'else()):
      z=read_full_vertex_graph_batch(binding,w,task,extraction_budget=eb,total_budget=cap,mode=mode);r=pack(z.batch,g,truth,kp)
      assert z.batch.maximum==raw.maximum
      if z.used_full:assert truth==n and r['L']==r['U']==n
      r.update(full=z.used_full,gate=z.gate,audit=z.audit,reason=z.reason);row[mode]=r
     rows.append(row)
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',required=True);a=p.parse_args()
 x=collect(a.seed);Path(a.out).write_text(json.dumps(x,separators=(',',':'),sort_keys=True));print(a.seed,len(x),flush=True)
