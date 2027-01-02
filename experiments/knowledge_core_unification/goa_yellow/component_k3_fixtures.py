"""Fresh actual positive-edge components from explicit HKB facts."""
import random
from .benchmark_adaptive_graph_batch import fixture,CAP
FAMILIES=('split_dense2','split_dense4','split_dense8','split_uneven','split_source_duplicates','split_functional','split_mixed','directed_path','dense_same_subject','clustered_mixed','functional_bipartite','sparse_multisource')
def make(h,Q,B,extract,n,f,seed):
 if not f.startswith('split_'):return fixture(h,Q,B,extract,n,f,seed)
 rng=random.Random(seed*1000+n);obs=[]
 if f=='split_dense2':groups=2
 elif f=='split_dense4':groups=4
 elif f=='split_dense8':groups=8
 elif f=='split_uneven':groups=5
 else:groups=4
 sizes=[n//groups+(i<n%groups)for i in range(groups)]
 if f=='split_uneven':
  sizes=[max(1,n//2),*([1]*3),n-max(1,n//2)-3]
  sizes=[s for s in sizes if s>0];assert sum(sizes)==n
 for g,size in enumerate(sizes):
  src=f'src{g}';p=f'g{g}_'
  for i in range(size):
   if f=='split_source_duplicates':a,r,b,s=p+'hub','r',p+'obj',f'src{g}_{i%3}'
   elif f=='split_functional':a,r,b,s=p+'hub','f'if i%2==0 else'g',p+f'z{i}',src
   elif f=='split_mixed' and g%3==1:
    a,r,b,s=p+f'v{i}','r',p+f'v{(i+1)%max(1,size)}',src
   elif f=='split_mixed' and g%3==2:
    a,r,b,s=p+'hub','f'if i%2==0 else'g',p+f'z{i}',src
   else:a,r,b,s=p+'hub','r',p+f'z{i}',src
   obs.append((a,r,b,s))
 roles=(h.Role('f','T','T',True),h.Role('g','T','T',True),h.Role('r','T','T',False));entities={x:'T'for a,p,b,s in obs for x in (a,b)}
 rows=list(enumerate(obs));rng.shuffle(rows);w=h.Map(entities,roles,tuple(h.Fact(f'r{i:05d}','C',a,p,b,s)for i,(a,p,b,s)in rows));subjects=tuple(sorted({a for a,p,b,s in obs}))
 q=Q('owner',w.version,'C',('f','g','r'),1,subjects=subjects,expected_scope_version=w.scope_versions['C'])
 eb=B(max_work_units=CAP,max_edges=n,max_nodes=2*n+8,max_seeds=len(subjects)+4,max_roles=8,max_lookups=max(16,len(subjects)*len(roles)),max_rows=n,max_role_checks=max(16,len(subjects)*len(roles)))
 v=extract(w,q,eb,owner='owner');assert v.complete and len(v.edges)==n
 return w,v,eb
