"""Actual explicit same-call max + K3 interval, compare separate full requests."""
import argparse,json
from pathlib import Path
from itertools import combinations
from .qualified_graph_batch import GraphBatchTask,OBJECTIVES,read_graph_batch,read_separate_control,read_topology_first_control
from .graph_batch_fixtures import make_fixture
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read
from .operators import CompatibilityGraph
from .cardinality_topology import cardinality_compatibility_witness
FAMILIES=('functional_bipartite','connected_odd_tail_first','dense_bip_odd_last','directed_path','hard_conflict_articulation','tripartite_dense','clustered_mixed','sparse_multisource')
SEEDS=(193101,193109,193131,193139,193151,193159);SIZES=(8,24,64,128);CAP=100_000_000


def make(h,Request,Budget,extract,n,f,seed):
 return make_fixture(h,Request,Budget,extract,n,f,seed)

def exact_k3(g):
 best=0
 for m in range(1<<g.size):
  vs=[i for i in range(g.size)if m>>i&1];n=len(vs)
  if n>best and all(not(g.forbidden[i]&m)and (g.rows[i]&m).bit_count()>=max(0,n-3)for i in vs):best=n
 return best


def run():
 h,classify,Request,Budget,extract,verify=load_actual();binding=bind_hkb_read(h.read);rows=[];fixtures=[]
 for seed in SEEDS:
  for n in SIZES:
   for f in FAMILIES:
    w,v,eb=make(h,Request,Budget,extract,n,f,seed);q=Request('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
    p=classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2);assert p.complete;g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden);lookup={x:i for i,x in enumerate(g.ids)}
    t=cardinality_compatibility_witness(w,v,eb,owner='owner',total_budget=CAP,mode='cardinality_direct');assert t.ok and t.independently_optimal;truth=t.cardinality
    kp=exact_k3(g)if n==8 else (2 if f=='functional_bipartite'else 3 if f in ('tripartite_dense','sparse_multisource')else None)
    fixtures.append(dict(seed=seed,fold='repeat'if seed in (193101,193109)else'held'if seed in (193131,193139)else'held2',n=n,family=f,maximum=truth,kplex_truth=kp,scope=w.scope_versions['C'],world=w.version,canonical_ids=len(g.ids),public_direct_seed_shape=len(q.subjects)<=8))
    for cap in (CAP,n*150,n*600):
     for share in (33,50):
      for im in ('direct_cover','disjoint_cover'):
       for method in ('monochromatic','monochromatic_topology','monochromatic_root_topology_audit','root_certificate','cardinality_direct','separate','topology_first'):
        t=GraphBatchTask(q,OBJECTIVES,share,method if method not in ('separate','topology_first')else'cardinality_direct',im,method=='monochromatic')
        fn=read_separate_control if method=='separate'else read_topology_first_control if method=='topology_first'else read_graph_batch
        r=fn(binding,w,t,extraction_budget=eb,total_budget=cap);assert r.work<=cap and not (r.execution_permitted or r.write_permitted or r.hkb_support_qualified)
        if r.maximum is not None:
         a=r.maximum;assert a.independently_optimal and a.count==truth and len(a.witness)==truth and all(g.rows[lookup[x]]>>lookup[y]&1 for x,y in combinations(a.witness,2))
        L=U=None
        if r.interval is not None:
         a=r.interval;assert a.ok and a.epistemic_kind=='hypothesis';L=a.L;U=a.U;assert 0<=L<=U<=n
         ids=[lookup[x]for x in a.lower.witness];mask=sum(1<<i for i in ids);assert L==len(ids)==len(set(ids))
         assert all(not(g.forbidden[i]&mask)and (g.rows[i]&mask).bit_count()>=max(0,L-3)for i in ids)
         if kp is not None:assert L<=kp<=U,(f,n,kp,L,U)
        assert r.complete==(r.maximum is not None and r.interval is not None)
        rows.append(dict(seed=seed,fold='repeat'if seed in (193101,193109)else'held'if seed in (193131,193139)else'held2',n=n,family=f,cap=cap,share=share,interval_method=im,mode=method,complete=r.complete,maximum=r.maximum.count if r.maximum else None,interval_verified=r.interval is not None,L=L,U=U,gap=U-L if U is not None else None,maximum_status=r.maximum_status,interval_status=r.interval_status,work=r.work,entry=r.entry_work,extraction=r.extraction_work,request=r.request_work,verification=r.verification_work,graph=r.graph_work,maxwork=r.maximum_work,intervalwork=r.interval_work,final=r.final_work,graph_builds=r.graph_builds,truth=truth,kplex_truth=kp))
 return dict(fixtures=fixtures,rows=rows)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();d=run();Path(a.out).write_text(json.dumps(d,separators=(',',':'),sort_keys=True));print(len(d['fixtures']),len(d['rows']))
