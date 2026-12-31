import argparse,json,time
from pathlib import Path
import numpy as np
from ..hkb.bound_world import paired
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_junction.benchmark import fixture,FACETS
from ..blue_wave17_junction.junction import fit,infer
from .tracker import compile,refresh,rebuild

def revise(owner,tr,number,*,single=False):
 _,body=owner.views();rows=tr.fit_rows;packets=[]
 for i in range(number):
  old=rows[i];other=next(r for r in rows[i+1:]+rows[:i] if r.labels!=old.labels)
  state={f:tuple(float(j==int(v))for j in range(3))for f,v in zip(FACETS,other.labels)}
  for pin in (old.pins[:1]if single else old.pins):
   r=body._active[pin[0]][1];packets.append(paired(r.event,r.group,'fit',r.left,r.predicate,r.right,{},state,revision=r.revision+1))
 owner.revise(tuple(packets),expected_digest=owner.digest())

def run(seed,n,changes):
 owner,fq,cq,held,hq,dims=fixture(seed,'overlap-noisy',n,72,48);model,models,cal=fit(owner,fq,cq,FACETS);model=models['junction'];t=time.perf_counter();tr=compile(owner,model,fq,cq);compile_ms=(time.perf_counter()-t)*1e3;rows=[]
 for change in changes:
  clone=ExperienceCore.restore(owner.snapshot());t=time.perf_counter();revise(clone,tr,change);revision_ms=(time.perf_counter()-t)*1e3
  t=time.perf_counter();delta,receipt=refresh(clone,tr);delta_ms=(time.perf_counter()-t)*1e3
  t=time.perf_counter();full,cal=rebuild(clone,tr);full_ms=(time.perf_counter()-t)*1e3
  assert delta.model.digest()==full.model.digest() and delta.model.theta==tr.model.theta and delta.fit_rows==full.fit_rows and delta.cal_rows==full.cal_rows
  rows.append(dict(seed=seed,n=n,changes=change,compile_ms=compile_ms,owner_revision_ms=revision_ms,delta_ms=delta_ms,exact_rebuild_ms=full_ms,delta_plus_owner_ms=delta_ms+revision_ms,rebuild_plus_owner_ms=full_ms+revision_ms,receipt=receipt,exact_count_bytes=sum(len(f.counts)*8 for f in model.factors),owner_snapshot_bytes=len(clone.snapshot()),theta=delta.model.theta,digest=delta.model.digest(),parity=True))
 return rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for s in (11801,11807,11813):
  for n in (144,384):
   q=run(s,n,(1,8,24));rows.extend(q);print([(r['seed'],r['n'],r['changes'],round(r['delta_ms'],1),round(r['exact_rebuild_ms'],1),r['receipt']['verified_unchanged'])for r in q],flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
