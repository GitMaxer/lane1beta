"""Independent actual development layouts: geometry precision, exact defects."""
from pathlib import Path
from statistics import median
from time import perf_counter
from collections import Counter
from types import SimpleNamespace
import json,random
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_persistent_shared_jan01.body import Body
from ..purple_shared_basis_jan01.codec import Policy,shape
from ..purple_integer_residual_jan01.decoder import Layout,Inverse,IntegerCache,Q
from ..purple_selective_integer_jan01.read import spectrum
from ..purple_native_gram_jan01.kernel import full_native
from ..purple_incremental_factor_jan01.factor import full
from .factor import pack,status
from .inverse import Candidate
P=Path(__file__).parent
DEV=((26311,48,'repeated',24),(26313,96,'correlated',48),(26317,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def run():
 rows=[]
 for seed,n,regime,c in DEV:
  o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=96<<10);rng=random.Random(seed)
  for p in b.gate.issued.pages:
   _,_,bits=p.metadata(b.gate.policy);ss=shape(p.slots,bits)
   if not ss:continue
   l=Layout.from_slots(ss,p.width,b.gate.policy.seed);G,_=full_native(l);f,bd=full(l,G);y=spectrum(p,l);raw=y.astype(float)/(Q*np.sqrt(l.width));ref=Inverse(f,IntegerCache(0,0))@raw;packms={};factors={};times={str(k):[]for k in(32,64)};stats={str(k):Counter()for k in(32,64)};exact={}
   for k in(32,64):z,ms=timed(lambda:pack(f,bd,G,k));factors[k]=z;packms[str(k)]=ms;exact[str(k)]=True
   for _ in range(3):
    for k in rng.sample([32,64],2):
     z=factors[k];out,ms=timed(lambda:Candidate(z,SimpleNamespace(stats=stats[str(k)]))@raw);times[str(k)].append(ms);exact[str(k)]&=np.array_equal(ref,out)and np.array_equal(l.forward_int(np.rint(out*Q).astype(np.int64)),y)
   assert all(exact.values());rows.append(dict(seed=seed,width=l.width,rank=l.r,condition=f.condition,pack_ms=packms,solve_ms=times,lower_bytes={str(k):len(factors[k].lower)for k in(32,64)},quant_res={str(k):factors[k].quant_res for k in(32,64)},stats={k:dict(v)for k,v in stats.items()},exact=exact));print(seed,l.width,l.r,round(f.condition,2),round(median(times['64']),3),round(median(times['32']),3),stats['32']['defect_steps'],flush=True)
 d=dict(dev=DEV,criterion='forced factorial precision/reserve arms fixed before held; no outcome-based selection; every candidate exact or explicit FP64 fallback',rows=rows,packed=status());(P/'development.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':run()
