import time,json,resource
import numpy as np
from online_algebra import *
SEEDS=(11101,11113,11117,11119)
def run(seed):
 r=np.random.default_rng(seed);schema=Schema();basis=OnlineBasis(schema);w=r.integers(0,5,(12,17));perm=r.permutation(5)
 def y(x):return int(perm[sum(w[a,v] for a,v in enumerate(x))%5])
 def draw(n,novel=False):
  out=r.integers(0,16,(n,12)).tolist()
  if novel:
   for row in out:row[3]=16
  return [tuple(map(int,x))for x in out]
 train=draw(256);val=draw(128);test=draw(512);nt=draw(256,True);nv=draw(64,True);add=draw(32,True)
 assert len(set(train+val+test+nt+nv+add))==len(train+val+test+nt+nv+add)
 vy=[y(x)for x in val];truth=np.array([y(x)for x in test]);nttruth=np.array([y(x)for x in nt]);ph=[]
 def check(name,x=test,v=val,labels=vy,tgt=truth):
  t=time.perf_counter();a=basis.predict(x,v,labels);pt=time.perf_counter()-t
  t=time.perf_counter();b,rank,nh=batch(schema,basis.active(),v,labels,x);bt=time.perf_counter()-t
  assert np.array_equal(a,b)and rank==len(basis.piv)
  ph.append(dict(stage=name,rank=rank,hypotheses=nh,correct=int((a==tgt).sum()),wrong=int(((a>=0)&(a!=tgt)).sum()),refuse=int((a<0).sum()),n=len(a),basis_bytes=basis.basis_bytes,online_query_s=pt,batch_fit_query_s=bt,epoch=basis.epoch))
 append_s=0
 for i,x in enumerate(train):
  t=time.perf_counter();basis.apply(f"e{i}",f"s{i}","append",-1,x,y(x));append_s+=time.perf_counter()-t
  if i+1 in (64,128,181,256):check(f"append_{i+1}")
 old_ids=schema.ids.copy();assert basis.add_atom(3)==16 and all(schema.ids[k]==v for k,v in old_ids.items())
 check("new_atom_before",nt,val,vy,nttruth)
 for i,x in enumerate(add):
  basis.apply(f"n{i}",f"n{i}","append",-1,x,y(x))
 val2=val+nv;vy2=vy+[y(x)for x in nv];check("new_atom_after",nt,val2,vy2,nttruth)
 check("old_after_expansion",test,val2,vy2,truth)
 # Correct a redundant source to conflicting actual evidence, compare batch.
 redundant=[z for z in basis.records if z not in basis.basis_sources][:16];assert len(redundant)==16
 orig={s:basis.records[s]for s in redundant};repair=[]
 for i,s in enumerate(redundant):
  old=basis.records[s];t=time.perf_counter();basis.apply(f"bad{i}",s,"correct",old.rev,y=(old.y+1)%5);repair.append(time.perf_counter()-t)
 check("contrary_revisions",test,val2,vy2,truth)
 for i,s in enumerate(redundant):
  old=basis.records[s];basis.apply(f"fix{i}",s,"correct",old.rev,y=orig[s].y)
  assert basis.history[(s,orig[s].rev)]==orig[s]
 check("corrected_revisions",test,val2,vy2,truth)
 for i,s in enumerate(redundant[:8]):
  old=basis.records[s];basis.apply(f"delr{i}",s,"retract",old.rev)
 check("retract_redundant",test,val2,vy2,truth)
 # Intentionally retract actual basis sources, independent full batch check.
 ids=list(basis.basis_sources)[:8];rebuild=[]
 for i,s in enumerate(ids):
  old=basis.records[s];t=time.perf_counter();basis.apply(f"delb{i}",s,"retract",old.rev);rebuild.append(time.perf_counter()-t)
 check("retract_basis",test,val2,vy2,truth)
 # duplicate receipt and malformed conflicts rejected without event/epoch change.
 n=len(basis.events);epoch=basis.epoch
 assert not basis.apply("e0","s0","append",-1,train[0],y(train[0]))
 for args in [("e0","s0","append",-1,train[0],(y(train[0])+1)%5),("bad","none","retract",0,None,None)]:
  try:basis.apply(*args);raise AssertionError("accepted bad")
  except ValueError:pass
  assert (len(basis.events),basis.epoch)==(n,epoch)
 return dict(seed=seed,phases=ph,append_s=append_s,nonbasis_repair_s=repair,basis_retract_s=rebuild,stats=basis.stats,events=len(basis.events),history=len(basis.history),schema_atoms=len(schema.ids),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 for seed in SEEDS:print(json.dumps(run(seed),separators=(',',':'),sort_keys=True),flush=True)
