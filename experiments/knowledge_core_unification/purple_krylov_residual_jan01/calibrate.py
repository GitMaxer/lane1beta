"""Development-only selector. No held outcomes supplied to policy."""
from pathlib import Path
from statistics import median
from collections import defaultdict
from time import perf_counter
from hashlib import sha256
import json,random,sys
from ..purple_integer_issued_query_jan01.world import make
from ..purple_persistent_shared_jan01.body import Body
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_pooled_geometry_jan01.read import cheap_meta
from .read import Reader,Policy,rank_bin,TOTAL
P=Path(__file__).parent
NUMPY_DEV=((25811,48,'repeated',24),(25813,96,'correlated',48),(25817,128,'unstructured',64))
NATIVE_DEV=((25821,48,'repeated',24),(25823,96,'correlated',48),(25827,128,'unstructured',64))
def build(seed,n,regime,c,mode,kernel):
 o,*_=make(seed,n,regime,c);b=Body.open(o,MPolicy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=TOTAL,pair_budget=96<<10);return b,Reader(b.gate,Policy(()),mode,fallback=False,kernel=kernel)
def run(kernel):
 DEV=NATIVE_DEV if kernel=='native'else NUMPY_DEV
 rows=[];groups=defaultdict(list)
 for seed,n,regime,c in DEV:
  a,full=build(seed,n,regime,c,'selected_full',kernel);b,pcg=build(seed,n,regime,c,'pcg',kernel);assert a.owner.dumps()==b.owner.dumps();rng=random.Random(seed)
  for p in a.gate.issued.pages:
   # Largest actual slot guarantees residual if page has one; all expected
   # positive slots independently use the same source proof path.
   keys=tuple(s.key for s in p.slots);m=cheap_meta(p,a.gate.policy,keys)
   if not m.coords or m.slots==1:continue
   times=defaultdict(list);exact=[]
   for _ in range(2):
    out={}
    for tag,r in rng.sample([('full',full),('pcg',pcg)],2):
     r.cold();t=perf_counter();out[tag]=r.read_batch(r.gate.issued,keys);times[tag].append((perf_counter()-t)*1e3)
    exact.append(out['pcg']==out['full']and all(s=='recovered'for s,_ in out['full']))
   z=dict(seed=seed,width=m.width,rank=m.r,slots=m.slots,bin=rank_bin(m.r),full_ms=times['full'],pcg_ms=times['pcg'],exact=exact,ratio=median(times['pcg'])/median(times['full']));rows.append(z);groups[(m.width,rank_bin(m.r))].append(z);print(seed,m.width,m.r,round(z['ratio'],2),all(exact),flush=True)
 bins=[];summary=[]
 for (w,r),zs in sorted(groups.items()):
  med=median(x['ratio']for x in zs);ok=len(zs)>=2 and all(all(x['exact'])for x in zs)and med<=.90;bins.append((w,r,ok));summary.append(dict(width=w,rank_bin=r,pages=len(zs),median_ratio=med,qualified=ok))
 result=dict(dev=DEV,kernel=kernel,criterion='at least two development page layouts, all exact, median cold selected-PCG/full-selected latency ratio <=0.90; unseen bin full; current hot factor full; after 3 repeated cold page uses full if factor fits',policy=bins,summary=summary,rows=rows);raw=json.dumps(result,indent=2)+'\n';(P/f'dev_policy_{kernel}.json').write_text(raw);print('frozen',sha256(raw.encode()).hexdigest(),bins,flush=True)
if __name__=='__main__':run(sys.argv[1]if len(sys.argv)>1 else'numpy')
