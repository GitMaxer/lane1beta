"""Fresh source-qualified trajectory comparisons, exact dense control."""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark import fixture,FACETS
from .junction import fit,infer
from .path import compile_path,read
from ..hkb.bound_world import calibration,HOME,PATHS
from ..hkb.trajectory import freeze
from ..blue_wave17_hypergraph.hypergraph import observations

def dense_push(owner,model,plan):
 _,p,_=infer(owner,model,{},model.facets,location=model.location)
 for i,(_,_,perm)in enumerate(plan.mapping):p=np.take(p,np.argsort(perm),axis=i)
 return p

def cached(owner,model,program,plan,p,cue,targets):
 if not model.current(owner) or not program.current() or plan.model!=model.digest() or plan.theta!=program.digest:return None
 index={dest:(src,perm)for src,dest,perm in plan.mapping};original={model.facets.index(index[i][0]):index[i][1].index(v)for i,v in cue.items()}
 for f in model.factors:
  sel=tuple(original.get(i,slice(None))for i in f.axes)
  if np.asarray(f.counts).reshape((3,)*len(f.axes))[sel].sum()==0:return None
 axes=tuple(i[1] for i in plan.mapping);q=p[tuple(cue.get(i,slice(None))for i in axes)];missing=tuple(i for i in axes if i not in cue);q=q.sum(axis=tuple(j for j,i in enumerate(missing)if i not in targets));ordered=tuple(i for i in missing if i in targets);q=q.transpose(tuple(ordered.index(i)for i in targets));return q/q.sum()

def run(seed):
 owner,fq,cq,held,hq,dims=fixture(seed,'overlap-noisy',144,72,48);model,models,cal=fit(owner,fq,cq,FACETS);model=models['junction'];body,maps,_=calibration(seed+951);program=freeze(body,HOME,('a','b'));rows=observations(held,hq,FACETS,'validate');rng=np.random.default_rng(seed+981);errors=[];timing={k:[]for k in ('factor','dense_rebuild','dense_cached')};refusal=0;plans=[];compile_ms=[];max_peak=0
 for path in PATHS:
  t=time.perf_counter();plan=compile_path(owner,model,program,path);compile_ms.append((time.perf_counter()-t)*1e3);dense=dense_push(owner,model,plan);plans.append(len(json.dumps(plan.mapping)))
  # Cue values from independent actual held source observation transformed by
  # known simulation ground truth maps solely for evaluation. No answer passed.
  for i,r in enumerate(rows):
   truth={f:v for f,v in zip(FACETS,r.labels)}
   for op in path:truth={maps[op][f][0]:maps[op][f][1][v]for f,v in truth.items()}
   axes=tuple(sorted(truth));hidden=tuple(sorted(map(int,rng.choice(len(axes),1+i%3,replace=False))));targets=tuple(axes[j]for j in hidden);cue={f:v for j,f in enumerate(axes) if j not in hidden for v in (truth[f],)}
   t=time.perf_counter();status,q,rec=read(owner,model,program,plan,cue,targets,location=model.location);timing['factor'].append((time.perf_counter()-t)*1e3)
   t=time.perf_counter();a=cached(owner,model,program,plan,dense_push(owner,model,plan),cue,targets);timing['dense_rebuild'].append((time.perf_counter()-t)*1e3)
   t=time.perf_counter();b=cached(owner,model,program,plan,dense,cue,targets);timing['dense_cached'].append((time.perf_counter()-t)*1e3)
   assert (q is None)==(a is None)==(b is None)
   if q is None:refusal+=1;continue
   err=max(float(np.max(abs(q-a))),float(np.max(abs(q-b))));assert err<1e-12;errors.append(err);max_peak=max(max_peak,rec['peak_tensor_cells'])
 return dict(seed=seed,source_records=2*(144+72+48),path_count=len(PATHS),cases=len(rows)*len(PATHS),refusal=refusal,parity=len(errors),max_error=max(errors),numeric_factor_bytes=sum(len(f.counts)*8 for f in model.factors),numeric_dense_cache_each_path=3**len(FACETS)*8,dense_cache_all_paths=3**len(FACETS)*8*len(PATHS),plan_json_mapping_bytes=sum(plans),max_peak_cells=max_peak,median_ms={k:float(np.median(v))for k,v in timing.items()},compile_median_ms=float(np.median(compile_ms)),native_ticks=0)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for s in (11423,11437,11443):
  r=run(s);rows.append(r);print(r,flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
