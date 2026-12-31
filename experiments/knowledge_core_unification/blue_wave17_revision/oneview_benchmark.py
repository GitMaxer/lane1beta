import argparse,json,time,statistics
from pathlib import Path
from ..blue_wave17_junction.benchmark import fixture,FACETS
from ..blue_wave17_junction.junction import fit
from ..global_merge.experience_core import ExperienceCore
from .tracker import compile,refresh as original_delta,rebuild as original_full
from .oneview import refresh,rebuild
from .benchmark import revise

def run(seed,n,changes):
 owner,fq,cq,held,hq,dims=fixture(seed,'overlap-noisy',n,72,48);_,models,_=fit(owner,fq,cq,FACETS);model=models['junction'];tr=compile(owner,model,fq,cq);rows=[]
 for m in changes:
  clone=ExperienceCore.restore(owner.snapshot());t=time.perf_counter();revise(clone,tr,m);owner_ms=(time.perf_counter()-t)*1e3
  modes={'original_full':original_full,'original_delta':original_delta,'oneview_full':rebuild,'oneview_delta':refresh};ms={k:[]for k in modes};outputs={}
  # Counterbalance traversal order and measure two real repeats per mode.
  for names in (tuple(modes),tuple(reversed(modes))):
   for k in names:
    t=time.perf_counter();x,r=modes[k](clone,tr);ms[k].append((time.perf_counter()-t)*1e3);outputs[k]=(x,r)
  assert len({x.model.digest()for x,_ in outputs.values()})==1 and all(x.model.theta==model.theta for x,_ in outputs.values());
  rows.append(dict(seed=seed,n=n,changes=m,owner_revision_ms=owner_ms,median_ms={k:float(statistics.median(v))for k,v in ms.items()},full_cost_ms={k:owner_ms+float(statistics.median(v))for k,v in ms.items()},cache_bytes=tr.cache_bytes(),owner_bytes=len(clone.snapshot()),count_bytes=sum(len(f.counts)*8 for f in model.factors),verified=outputs['oneview_delta'][1]['verified_unchanged'],parity=True))
 return rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();rows=[]
 for seed in (11831,11839,11863):
  for n in (144,384):
   r=run(seed,n,(1,8));rows.extend(r);print([(q['seed'],q['n'],q['changes'],q['median_ms'])for q in r],flush=True);Path(a.out).write_text(json.dumps(rows,indent=2))
