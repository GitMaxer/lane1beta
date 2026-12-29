import json,time,resource,itertools
import numpy as np
from online_algebra import Schema,OnlineBasis
from compiled_atoms import CompiledAtoms
SEEDS=(12101,12107,12109);N=100000
def run(seed):
 r=np.random.default_rng(seed);schema=Schema();b=OnlineBasis(schema);w=r.integers(0,5,(12,17));w[[0,2,4,5,7,8,10,11]]=0;perm=r.permutation(5)
 def y(x):return int(perm[sum(w[a,v]for a,v in enumerate(x))%5])
 def draw(n,novel=False):
  x=r.integers(0,16,(n,12)).tolist()
  if novel:
   for row in x:row[3]=16
  return [tuple(map(int,row))for row in x]
 fit=draw(256);val=draw(128);test=draw(N);assert len(set(fit+val+test))==len(fit+val+test)
 for i,x in enumerate(fit):b.apply(f"e{i}",f"s{i}","append",-1,x,y(x))
 vy=[y(x)for x in val];t=time.perf_counter();c=CompiledAtoms(b,val,vy);compile_s=time.perf_counter()-t
 # Warmup same query shapes. Matched repeated timings, outputs checked.
 q=test[:4096];a=b.predict(q,val,vy);z=c.point(q);assert np.array_equal(a,z)
 dense=[];compiled=[]
 for i in range(3):
  t=time.perf_counter();a=b.predict(q,val,vy);dense.append(time.perf_counter()-t)
  t=time.perf_counter();z=c.point(q);compiled.append(time.perf_counter()-t);assert np.array_equal(a,z)
 t=time.perf_counter();out=c.point(test);full_s=time.perf_counter()-t
 truth=np.array([y(x)for x in test]);assert np.array_equal(out,truth)
 partial=[];correct=refuse=0;lat=0.
 for i in range(512):
  sets=[(v,)for v in test[i]]
  for a in r.choice(12,4,replace=False):
   v=test[i][a];sets[a]=tuple(sorted({v,(v+1)%16,(v+3)%16}))
  t=time.perf_counter();p=c.partial(sets);lat+=time.perf_counter()-t
  if i<32:
   xx=list(itertools.product(*sets));v=b.predict(xx,val,vy);z=set(v);expected=next(iter(z))if len(z)==1 and -1 not in z else -1
   assert p==expected
  # Actual law evaluation only, no target before query.
  vals=[set(int(w[a,v])for v in ss)for a,ss in enumerate(sets)]
  actual=int(perm[sum(next(iter(z))for z in vals)%5]) if all(len(z)==1 for z in vals)else -1
  assert p==actual
  correct+=int(p>=0);refuse+=int(p<0)
 # Append new atom; old certificate must refuse all even prior records. Fresh
 # compile with old evidence must refuse new atom; new source evidence restores.
 old=c;assert b.add_atom(3)==16 and not old.current
 assert np.all(old.point(q)<0)and old.partial([(v,)for v in q[0]])<0
 nu=draw(256,True);nv=draw(64,True);add=draw(32,True)
 c0=CompiledAtoms(b,val,vy);assert np.all(c0.point(nu)<0)
 for i,x in enumerate(add):b.apply(f"n{i}",f"n{i}","append",-1,x,y(x))
 v2=val+nv;vy2=vy+[y(x)for x in nv];c1=CompiledAtoms(b,v2,vy2);actual=np.array([y(x)for x in nu])
 assert np.array_equal(c1.point(nu),actual);assert np.array_equal(c1.point(q),truth[:4096]);assert not c0.current
 # Contradict a redundant actual source => invalidate old certificate; qualify
 # cannot output a guess. Correction restores exact independent source scope.
 non=next(k for k in b.records if k not in b.basis_sources);oldr=b.records[non]
 b.apply("wrong",non,"correct",oldr.rev,y=(oldr.y+1)%5);assert not c1.current
 bad=CompiledAtoms(b,v2,vy2);assert np.all(bad.point(q)<0)
 b.apply("restore",non,"correct",oldr.rev+1,y=oldr.y)
 good=CompiledAtoms(b,v2,vy2);assert np.array_equal(good.point(q),truth[:4096])
 return dict(seed=seed,full_correct=N,proof_partial=32,partial_correct=correct,partial_refuse=refuse,
   matched_dense_s=dense,matched_compiled_s=compiled,full_s=full_s,partial_s=lat,compile_s=compile_s,
   old_bytes=c.bytes,new_bytes=good.bytes,schemas=len(schema.ids),new_correct=len(nu),stale_controls=4,
   peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 for seed in SEEDS:print(json.dumps(run(seed),separators=(',',':'),sort_keys=True),flush=True)
