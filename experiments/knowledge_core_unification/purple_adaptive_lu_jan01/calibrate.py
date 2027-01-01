"""Dev-only structural amortization calibration; frozen before held worlds.
No held labels or outcomes. Policy uses residual dimension/fraction, row fit,
cache coverage and repeated geometry address demand only.
"""
from pathlib import Path
from time import perf_counter
from collections import defaultdict
from math import ceil
import json,random,statistics
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_persistent_shared_jan01.body import Body
from .read import AdaptiveReader,Policy,geometry_shape,bin_id
from .lu import row_bytes
P=Path(__file__).parent
DEV=((25501,48,'repeated',24),(25503,96,'correlated',48),(25505,96,'unstructured',48))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3

def run():
 rows=[]
 for seed,n,regime,cs in DEV:
  b,*_=make(seed,n,regime,cs);a=Body.open(b,MPolicy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=224<<10,pair_budget=64<<10,share_metadata=True);x=a.gate.issued;r=AdaptiveReader(a.gate,Policy(()));rng=random.Random(seed);pages=sorted(x.pages,key=lambda p:sum(p.metadata(x.memory.policy)[2]));selected=tuple(dict.fromkeys((pages[0],pages[len(pages)//2],pages[-1],max(pages,key=lambda p:len(p.slots)))))
  for p in selected:
   for ks in tuple(dict.fromkeys((tuple(s.key for s in p.slots[:1]),tuple(s.key for s in p.slots[:4]),tuple(s.key for s in p.slots)))):
    l,coords=geometry_shape(p,x.memory.policy,ks)
    if l is None or len(l.keys)==1:continue
    truth=x.read_batch(ks);r.cold();assert r.read_batch(x,ks,force='full')==truth;assert r.read_batch(x,ks,force='full')==truth
    v,cold=timed(lambda:r.read_batch(x,ks,force='row'));assert v==truth;times={'full':[],'row':[]}
    for _ in range(7):
     for m in rng.sample(('full','row'),2):
      v,t=timed(lambda:r.read_batch(x,ks,force=m));assert v==truth;times[m].append(t)
    a0=statistics.median(times['full']);b0=statistics.median(times['row']);rr=dict(seed=seed,regime=regime,width=p.width,r=l.r,k=len(coords),bin=bin_id(l.r,len(coords)),slots=len(p.slots),requested=len(ks),row_fit=row_bytes(l.r)*len(coords)<=r.cache.budget,full_ms=a0,row_hot_ms=b0,row_cold_ms=cold,gain=a0-b0,cold_extra=max(0.,cold-b0),row_cache=r.cache.accounting());rows.append(rr);print(seed,rr['bin'],l.r,len(coords),round(a0,3),round(b0,3),round(cold,3),flush=True)
 bins=defaultdict(list)
 for r in rows:
  if r['row_fit']and 2*r['k']<=r['r']:bins[r['bin']].append(r)
 policy=[];cal=[]
 for k in sorted(bins):
  a=bins[k];gain=float(np.quantile([r['gain']for r in a],.25));base=float(np.median([r['full_ms']for r in a]));extra=float(np.quantile([r['cold_extra']for r in a],.75));hot=gain>max(.10,.05*base);need=max(3,ceil(1.25*extra/gain)+2)if hot else None
  if need is not None and need>128:need=None
  policy.append((k,hot,need));cal.append(dict(bin=k,samples=len(a),gain_q25_ms=gain,full_median_ms=base,cold_extra_q75_ms=extra,hot=hot,required_streak=need))
 return dict(version='dev-amortization-v1',dev=DEV,method='q25 dev hot gain > max(.10ms,5% median full); q75 cold extra / q25 gain *1.25 +2, min3 max128; unknown/dense/row-no-fit full; row subset hot only if dev positive',samples=rows,calibration=cal,policy=policy)
if __name__=='__main__':
 x=run();(P/'dev_policy.json').write_text(json.dumps(x,indent=2)+'\n');print('frozen',x['policy'],flush=True)
