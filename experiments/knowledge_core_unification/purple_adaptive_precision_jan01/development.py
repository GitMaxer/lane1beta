"""Independent actual geometry calibration; policy frozen before held."""
from pathlib import Path
from statistics import median
from time import perf_counter
from math import ceil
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
from ..purple_packed_factor_jan01.factor import pack
from ..purple_packed_factor_jan01.inverse import Candidate
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .cache import budget_estimate,RANK_MIN
P=Path(__file__).parent
DEV=((26401,48,'repeated',24),(26403,96,'correlated',48),(26407,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def run():
 rows=[]
 for seed,n,regime,c in DEV:
  o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=0);rng=random.Random(seed)
  for p in b.gate.issued.pages:
   _,_,bits=p.metadata(b.gate.policy);ss=shape(p.slots,bits)
   if not ss:continue
   l=Layout.from_slots(ss,p.width,b.gate.policy.seed);(G,_),gm=timed(lambda:full_native(l));(f,bd),fm=timed(lambda:full(l,G));y=spectrum(p,l);raw=y.astype(float)/(Q*np.sqrt(l.width));ref=Inverse(f,IntegerCache(0,0))@raw;packms={};factors={};times={str(k):[]for k in(32,64)}
   for k in(32,64):z,ms=timed(lambda:pack(f,bd,G,k));factors[k]=z;packms[str(k)]=ms
   for _ in range(5):
    for k in rng.sample([32,64],2):
     z=factors[k];out,ms=timed(lambda:Candidate(z,SimpleNamespace(stats=Counter()))@raw);times[str(k)].append(ms);assert np.array_equal(ref,out)and np.array_equal(l.forward_int(np.rint(out*Q).astype(np.int64)),y)
   est=budget_estimate(ss,p.width,b.gate.policy.seed,l.signature);actual={str(k):heap(l.signature)+heap(factors[k])+200 for k in(32,64)};rows.append(dict(seed=seed,width=l.width,rank=l.r,direct=f.direct,gram_ms=gm,factor_ms=fm,pack_ms=packms,solve_ms=times,estimated={'64':est[3],'32':est[4]},actual=actual));print(seed,l.width,l.r,round(gm+fm+packms['64'],2),round(median(times['32'])-median(times['64']),3),est[3],actual['64'],flush=True)
 thresholds={}
 for w in(256,512):
  rs=[r for r in rows if r['width']==w and r['rank']>=RANK_MIN and not r['direct']];costs=[r['gram_ms']+r['factor_ms']+r['pack_ms']['64']for r in rs];gains=[median(r['solve_ms']['32'])-median(r['solve_ms']['64'])for r in rs];a=median(costs)if costs else 0;b=median(gains)if gains else 0;thresholds[str(w)]=min(256,max(8,ceil(2*a/b)))if b>0 else 256
 d=dict(dev=DEV,criterion='twice median full rebuild/median per-solve gain, clamp8..256, only high-rank actual geometry; no held outcome',thresholds=thresholds,rows=rows);(P/'development.json').write_text(json.dumps(d,indent=2)+'\n');print('thresholds',thresholds,flush=True)
if __name__=='__main__':run()
