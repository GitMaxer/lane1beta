import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark import fixture,FACETS
from .junction import fit,infer
from .path import compile_path,read,_ISSUED
from .batch import read_many
from .path_benchmark import dense_push,cached
from ..hkb.bound_world import calibration,HOME,PATHS
from ..hkb.trajectory import freeze
from ..blue_wave17_hypergraph.hypergraph import observations

def dense_batch(owner,model,program,requests,full):
 # Strong warm dense baseline: one current validation + same source-query
 # deduplication. Retains the full dense source distribution in cache.
 assert model.current(owner) and program.current();generation=owner.digest();md=model.digest();pd=program.digest;verified=set();cache={};out=[]
 for plan,cue,targets in requests:
  if id(plan) not in verified:
   pin=_ISSUED[id(plan)];assert pin[0]() is plan and pin[1]==plan.digest() and plan.model==md and plan.theta==pd;verified.add(id(plan))
  idx={dest:(src,perm)for src,dest,perm in plan.mapping};c=tuple(sorted((model.facets.index(idx[i][0]),idx[i][1].index(v))for i,v in cue.items()));t=tuple(model.facets.index(idx[i][0])for i in targets);perms=tuple(idx[i][1]for i in targets);key=c,t
  if key not in cache:
   d=dict(c);ok=all(np.asarray(f.counts).reshape((3,)*len(f.axes))[tuple(d.get(i,slice(None))for i in f.axes)].sum()>0 for f in model.factors)
   if not ok:cache[key]=None
   else:
    q=full[tuple(d.get(i,slice(None))for i in range(len(model.facets)))];missing=tuple(i for i in range(len(model.facets))if i not in d);q=q.sum(axis=tuple(j for j,i in enumerate(missing)if i not in t));ordered=tuple(i for i in missing if i in t);q=q.transpose(tuple(ordered.index(i)for i in t));cache[key]=q/q.sum()
  q=cache[key]
  if q is not None:
   q=q.copy()
   for axis,perm in enumerate(perms):q=np.take(q,np.argsort(perm),axis=axis)
  out.append(q)
 assert owner.digest()==generation and model.current(owner) and program.current() and program.digest==pd
 return tuple(out)

def run(seed,repeat=4):
 owner,fq,cq,held,hq,dims=fixture(seed,'overlap-noisy',144,72,48);_,models,_=fit(owner,fq,cq,FACETS);model=models['junction'];body,maps,_=calibration(seed+951);program=freeze(body,HOME,('a','b'));rows=observations(held,hq,FACETS,'validate');rng=np.random.default_rng(seed+981);plans=[compile_path(owner,model,program,p)for p in PATHS];dense={id(p):dense_push(owner,model,p)for p in plans};req=[]
 # Same underlying held source cases projected into distinct ordered paths,
 # thereby realistic trajectory query reuse. No hidden target supplied.
 for i,r in enumerate(rows):
  hidden=tuple(sorted(map(int,rng.choice(len(FACETS),1+i%3,replace=False))));source_targets=tuple(FACETS[j]for j in hidden);source_cue={f:v for j,(f,v)in enumerate(zip(FACETS,r.labels))if j not in hidden}
  for plan in plans:
   m={s:(d,p)for s,d,p in plan.mapping};cue={m[i][0]:m[i][1][v]for i,v in source_cue.items()};targets=tuple(m[i][0]for i in source_targets);req.append((plan,cue,targets))
 req=tuple(req);timing={k:[]for k in ('scalar','batch','dense_cached','dense_batch')};_,full,_=infer(owner,model,{},model.facets,location=model.location);err=0
 for _ in range(repeat):
  t=time.perf_counter();a=[read(owner,model,program,*r,location=model.location)[1]for r in req];timing['scalar'].append((time.perf_counter()-t)*1e3)
  t=time.perf_counter();b,rec=read_many(owner,model,program,req);timing['batch'].append((time.perf_counter()-t)*1e3)
  t=time.perf_counter();c=[cached(owner,model,program,p,dense[id(p)],cue,targets)for p,cue,targets in req];timing['dense_cached'].append((time.perf_counter()-t)*1e3)
  t=time.perf_counter();d=dense_batch(owner,model,program,req,full);timing['dense_batch'].append((time.perf_counter()-t)*1e3)
  for x,y,z,w in zip(a,b,c,d):
   assert (x is None)==(y.probability is None)==(z is None)==(w is None)
   if x is not None:err=max(err,float(np.max(abs(x-y.probability))),float(np.max(abs(x-z))),float(np.max(abs(x-w))))
  assert err<1e-12
 return dict(seed=seed,requests=len(req),repeat=repeat,source_queries=rec['unique_source_queries'],refused=sum(x is None for x in a),max_error=err,median_ms={k:float(np.median(v))for k,v in timing.items()},factor_numeric_bytes=sum(len(f.counts)*8 for f in model.factors),dense_source_numeric_bytes=full.nbytes,native_ticks=0)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for s in (11471,11483,11489):
  r=run(s);rows.append(r);print(r,flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
