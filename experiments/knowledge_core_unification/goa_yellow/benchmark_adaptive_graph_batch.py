import argparse,json,random
from pathlib import Path
from dataclasses import asdict
from itertools import combinations
from .adaptive_graph_batch import *
from .qualified_graph_batch import read_graph_batch,OBJECTIVES
from .graph_batch_fixtures import make_fixture
from .test_grouped_fact_masks import load_actual
from .hkb_direct import bind_hkb_read
from .operators import CompatibilityGraph
from .cardinality_topology import cardinality_compatibility_witness
from .monochromatic_triangle import solve_mono_direct
from .benchmark_qualified_graph_batch import exact_k3

OLD=('functional_bipartite','connected_odd_tail_first','dense_bip_odd_last','directed_path','hard_conflict_articulation','tripartite_dense','clustered_mixed','sparse_multisource')
NEW=('wide_functional','dense_same_subject','duplicate_multisource','random_single_source','noisy_functional_hubs','typed_cycle_chords','source_rich_hubs','multisource_duplicate_clusters')
FAMILIES=OLD+NEW
FOLDS={'fit':(245101,245109),'cal':(245131,245139),'held':(245151,245159,245171)}
SIZES=(8,24,64,128);CAP=100_000_000

def fixture(h,Q,B,extract,n,f,seed):
 if f in OLD:return make_fixture(h,Q,B,extract,n,f,seed)
 rng=random.Random(seed*1000+n);obs=[];roles=tuple(h.Role(p,'T','T',p.startswith('f'))for p in ('f0','f1','f2','f3','f4','f5','r','s'))
 hubs=max(3,n//6)
 for i in range(n):
  if f=='wide_functional': a,p,b,s='hub',f'f{i%6}',f'z{i}','one'
  elif f=='dense_same_subject':a,p,b,s='hub',rng.choice(('r','s')),f'z{i}','one'
  elif f=='duplicate_multisource':a,p,b,s='hub','r','z',f's{i%max(2,n//4)}'
  elif f=='random_single_source':a,p,b,s=f'h{rng.randrange(hubs)}',rng.choice(('f0','f1','r','s')),f'h{rng.randrange(hubs)}','one'
  elif f=='noisy_functional_hubs':a,p,b,s=f'h{rng.randrange(max(1,hubs//2))}',rng.choice(('f0','f1','f2','r')),f'z{rng.randrange(n//2+1)}',f's{rng.randrange(2)}'
  elif f=='typed_cycle_chords':a,p,b,s=f'h{i%hubs}',rng.choice(('f0','r','s')),f'h{(i%hubs+1+rng.randrange(2))%hubs}','one'
  elif f=='source_rich_hubs':a,p,b,s=f'h{rng.randrange(hubs)}',rng.choice(('f0','f1','r','s')),f'z{rng.randrange(n//4+1)}',f's{rng.randrange(max(2,n//4))}'
  elif f=='multisource_duplicate_clusters':a,p,b,s=f'h{rng.randrange(3)}',rng.choice(('f0','r')),f'z{rng.randrange(3)}',f's{rng.randrange(4)}'
  else:raise ValueError(f)
  obs.append((a,p,b,s))
 entities={x:'T'for a,p,b,s in obs for x in (a,b)};rows=list(enumerate(obs));rng.shuffle(rows)
 w=h.Map(entities,roles,tuple(h.Fact(f'r{i:05d}','C',a,p,b,s)for i,(a,p,b,s)in rows));subjects=tuple(sorted({a for a,p,b,s in obs}))
 q=Q('owner',w.version,'C',tuple(r.name for r in roles),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
 eb=B(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,max_roles=8,max_lookups=max(16,len(subjects)*len(roles)),max_rows=n,max_role_checks=max(16,len(subjects)*len(roles)))
 v=extract(w,q,eb,owner='owner');assert v.complete and len(v.edges)==n
 return w,v,eb

def metric(r):return (int(r['complete']),int(r['maximum'] is not None)+int(r['L'] is not None),r['L']-r['U'] if r['L'] is not None else 0,-r['work'])
def agg(rows):return tuple(sum(a)for a in zip(*(metric(r)for r in rows))) if rows else (0,0,0,0)
def pack(r,g,truth,kp):
 assert r.work<=r.budget and not(r.execution_permitted or r.write_permitted or r.hkb_support_qualified)
 ix={k:i for i,k in enumerate(g.ids)}
 if r.maximum:
  a=r.maximum;assert a.independently_optimal and a.count==truth and len(a.witness)==truth
  assert all(g.rows[ix[x]]>>ix[y]&1 for x,y in combinations(a.witness,2))
 L=U=None
 if r.interval:
  a=r.interval;assert a.ok and a.epistemic_kind=='hypothesis';L=a.L;U=a.U
  assert 0<=L<=U<=g.size
  ids=[ix[x]for x in a.lower.witness];mask=sum(1<<i for i in ids);assert L==len(ids)==len(set(ids))
  assert all(not(g.forbidden[i]&mask)and(g.rows[i]&mask).bit_count()>=max(0,L-3)for i in ids)
  if kp is not None:assert L<=kp<=U
 assert r.complete==(r.maximum is not None and r.interval is not None)
 return dict(complete=r.complete,maximum=r.maximum.count if r.maximum else None,L=L,U=U,work=r.work,maxwork=r.maximum_work,intervalwork=r.interval_work,graph=r.graph_work,extract=r.extraction_work,verify=r.verification_work,maxstatus=r.maximum_status,intstatus=r.interval_status,graph_builds=r.graph_builds)

def collect(fold):
 h,classify,Q,B,extract,verify=load_actual();binding=bind_hkb_read(h.read);rows=[]
 for seed in FOLDS[fold]:
  for n in SIZES:
   for fam in FAMILIES:
    w,v,eb=fixture(h,Q,B,extract,n,fam,seed);q=Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
    p=classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=n+n*(n-1)//2);assert p.complete;g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden)
    t=cardinality_compatibility_witness(w,v,eb,owner='owner',total_budget=CAP,mode='cardinality_direct');assert t.ok and t.independently_optimal;truth=t.cardinality
    kp=exact_k3(g)if n==8 else None
    if n==8:
     assert truth==max(sum(bool(mask>>i&1)for i in range(n))for mask in range(1<<n) if all((g.rows[i]&mask).bit_count()>=mask.bit_count()-1 for i in range(n)if mask>>i&1))
    direct=solve_mono_direct(g,CAP)
    for cap in (150*n,600*n,1200*n,CAP):
     tm=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover');tt=GraphBatchTask(q,OBJECTIVES,50,T,'direct_cover')
     a=read_graph_batch(binding,w,tm,extraction_budget=eb,total_budget=cap);b=read_graph_batch(binding,w,tt,extraction_budget=eb,total_budget=cap)
     x=run_feature_arm(binding,w,tm,extraction_budget=eb,total_budget=cap,forced=M);y=run_feature_arm(binding,w,tm,extraction_budget=eb,total_budget=cap,forced=T)
     assert x.features==y.features and x.feature_work==y.feature_work
     if x.features is not None and direct.complete:assert x.features.mono_lower<=direct.work<=x.features.mono_upper
     rows.append(dict(fold=fold,seed=seed,n=n,family=fam,cap=cap,truth=truth,k3=kp,world=w.version,scope=w.scope_versions['C'],features=asdict(x.features)if x.features else None,fee=x.feature_work,
            fixed_m=pack(a,g,truth,kp),fixed_t=pack(b,g,truth,kp),paid_m=pack(x.batch,g,truth,kp),paid_t=pack(y.batch,g,truth,kp)))
 return rows
GRID=(0,25,50,100,150,250,333,500,667,750,900,1000,1500,2000,5000)
def select(row,rule):
 f=row['features']
 if f is None:return row['paid_m']
 x=f[rule.feature];return row['paid_t']if (x>=rule.threshold if rule.direction=='ge'else x<rule.threshold)else row['paid_m']
def fit(rows):
 rules=[ExplicitRule(f,t,d)for f in FEATURES for t in GRID for d in ('ge','lt')]
 return max(rules,key=lambda r:agg([select(x,r)for x in rows]))
def summarize(rows,rule):
 return {k:agg([x[k]for x in rows])for k in ('fixed_m','fixed_t','paid_m','paid_t')}|{'rule':agg([select(x,rule)for x in rows]),'paid_oracle':agg([max((x['paid_m'],x['paid_t']),key=metric)for x in rows])}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--fold',choices=tuple(FOLDS),required=True);p.add_argument('--out',required=True);a=p.parse_args()
 rows=collect(a.fold);Path(a.out).write_text(json.dumps(rows,sort_keys=True,separators=(',',':')));print(a.fold,len(rows),flush=True)
