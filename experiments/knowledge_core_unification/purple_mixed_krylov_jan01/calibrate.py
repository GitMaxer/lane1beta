"""Disjoint actual development pages. Freeze candidate variants before held."""
from pathlib import Path
from statistics import median
from collections import defaultdict
from time import perf_counter
from hashlib import sha256
import json,random
from ..purple_integer_issued_query_jan01.world import make
from ..purple_persistent_shared_jan01.body import Body
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_krylov_residual_jan01.read import Reader as Prior,Policy as PriorPolicy
from .read import Reader,Policy,rank_bin,TOTAL
from .fused import VARIANTS
P=Path(__file__).parent
DEV=((25911,48,'repeated',24),(25913,96,'correlated',48),(25917,128,'unstructured',64))
MODES=('selected_full','prior_native',*VARIANTS)
def build(seed,n,regime,c,mode):
 o,*_=make(seed,n,regime,c);b=Body.open(o,MPolicy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=96<<10);r=Prior(b.gate,PriorPolicy(()),'pcg',fallback=False,kernel='native')if mode=='prior_native'else Reader(b.gate,Policy(()),mode,fallback=False);return b,r
def run():
 rows=[];groups=defaultdict(list)
 for seed,n,regime,c in DEV:
  arms={m:build(seed,n,regime,c,m)for m in MODES};a=arms['selected_full'][0];assert all(x.owner.dumps()==a.owner.dumps()for x,_ in arms.values());rng=random.Random(seed)
  for p in a.gate.issued.pages:
   keys=tuple(s.key for s in p.slots);m=cheap_meta(p,a.gate.policy,keys)
   if not m.coords or m.slots==1:continue
   times=defaultdict(list);exact={tag:[]for tag in MODES}
   for _ in range(2):
    out={}
    for tag in rng.sample(list(MODES),len(MODES)):
     _,r=arms[tag];r.cold();t=perf_counter();out[tag]=r.read_batch(r.gate.issued,keys);times[tag].append((perf_counter()-t)*1e3)
    for tag in MODES:exact[tag].append(out[tag]==out['selected_full']and all(s=='recovered'for s,_ in out['selected_full']))
   ratios={k:median(times[k])/median(times['selected_full'])for k in MODES};prior={k:median(times[k])/median(times['prior_native'])for k in VARIANTS};z=dict(seed=seed,width=m.width,rank=m.r,slots=m.slots,bin=rank_bin(m.r),ms=dict(times),exact=exact,ratio_full=ratios,ratio_prior=prior);rows.append(z);groups[(m.width,rank_bin(m.r))].append(z);print(seed,m.width,m.r,{k:round(ratios[k],2)for k in MODES},all(all(v)for v in exact.values()),flush=True)
 bins=[];summary=[]
 for (w,r),zs in sorted(groups.items()):
  medf={k:median(x['ratio_full'][k]for x in zs)for k in VARIANTS};medp={k:median(x['ratio_prior'][k]for x in zs)for k in VARIANTS};eligible=[k for k in VARIANTS if len(zs)>=2 and all(all(x['exact'][k])for x in zs)and medf[k]<=.90 and medp[k]<=.90];winner=min(eligible,key=lambda k:(medf[k],VARIANTS.index(k)))if eligible else'full';bins.append((w,r,winner));summary.append(dict(width=w,rank_bin=r,pages=len(zs),median_ratio_full=medf,median_ratio_prior=medp,eligible=eligible,selected=winner))
 # Strongest fixed mixed comparator chosen once from aggregate dev results.
 fixed=min(('mixed1','mixed2'),key=lambda k:(median(x['ratio_full'][k]for x in rows),k));paired='stage64_1'if fixed=='mixed1'else'stage64';result=dict(dev=DEV,criterion='>=2 independent development page layouts, all exact, median cold candidate/selected-full and candidate/W32 native both <=.90; fastest qualifying; unknown bin full; already-hot full; third repeated cold layout full when factor fits. Strongest fixed mixed selected by aggregate dev median, same-schedule FP64 control retained.',policy=bins,summary=summary,fixed_mixed=fixed,paired_fp64=paired,rows=rows);raw=json.dumps(result,indent=2)+'\n';(P/'dev_policy.json').write_text(raw);print('frozen',sha256(raw.encode()).hexdigest(),bins,'fixed',fixed,paired,flush=True)
if __name__=='__main__':run()
