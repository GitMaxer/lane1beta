import argparse,json,time,statistics
from pathlib import Path
from ..hkb.contract import encode
from ..blue_wave17_junction.benchmark import fixture,FACETS
from ..blue_wave17_junction.junction import fit
from ..global_merge.experience_core import ExperienceCore
from .tracker import compile as full_compile
from .oneview import refresh as full_delta,rebuild
from .compact import compile,refresh
from .benchmark import revise

def run(seed,n,changes):
 owner,fq,cq,held,hq,dims=fixture(seed,'overlap-noisy',n,72,48);_,models,_=fit(owner,fq,cq,FACETS);model=models['junction'];full=full_compile(owner,model,fq,cq);compact=compile(owner,model,fq,cq);rows=[];inventory_bytes=len(encode([q.decode()for q in (*fq,*cq)]))
 for m in changes:
  clone=ExperienceCore.restore(owner.snapshot());t=time.perf_counter();revise(clone,full,m);revision_ms=(time.perf_counter()-t)*1e3
  modes={'oneview_full':lambda:rebuild(clone,full),'oneview_delta':lambda:full_delta(clone,full),'compact':lambda:refresh(clone,compact,fq,cq)};ms={k:[]for k in modes};outputs={}
  for names in (tuple(modes),tuple(reversed(modes))):
   for k in names:
    t=time.perf_counter();x,r=modes[k]();ms[k].append((time.perf_counter()-t)*1e3);outputs[k]=(x,r)
  assert len({x.model.digest()for x,_ in outputs.values()})==1 and all(x.model.theta==model.theta for x,_ in outputs.values());x,r=outputs['compact'];rows.append(dict(seed=seed,n=n,changes=m,revision_ms=revision_ms,median_ms={k:float(statistics.median(v))for k,v in ms.items()},full_cost_ms={k:revision_ms+float(statistics.median(v))for k,v in ms.items()},full_tracker_proxy_bytes=full.cache_bytes(),compact_json_bytes=len(compact.wire()),compact_numeric_proxy_bytes=compact.packed_bytes(),shared_query_inventory_bytes=inventory_bytes,compact_with_inventory_json_bytes=len(compact.wire())+inventory_bytes,owner_snapshot_bytes=len(clone.snapshot()),count_bytes=sum(len(f.counts)*8 for f in model.factors),verified=r['verified_unchanged'],parity=True))
 return rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for seed in (11867,11887,11897):
  for n in (144,384):
   r=run(seed,n,(1,8));rows.extend(r);print([(q['seed'],q['n'],q['changes'],q['median_ms'],q['full_tracker_proxy_bytes'],q['compact_with_inventory_json_bytes'])for q in r],flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
