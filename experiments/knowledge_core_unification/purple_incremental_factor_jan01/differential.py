"""Independent development numeric differential, not a held policy input."""
from pathlib import Path
from dataclasses import replace
from time import perf_counter
from collections import Counter
import json,random
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_persistent_shared_jan01.body import Body
from ..purple_shared_basis_jan01.codec import Policy,shape
from ..purple_integer_residual_jan01.decoder import Layout,Inverse,IntegerCache,Q
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_krylov_residual_jan01.rank_audit import full_rank_mod,PRIMES
from .factor import full,incremental,overlap
P=Path(__file__).parent
DEV=((26021,48,'repeated',24),(26023,96,'correlated',48),(26027,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def run():
 out=[]
 for seed,n,regime,c in DEV:
  o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=96<<10);rng=random.Random(seed);nr=np.random.default_rng(seed)
  for p in b.gate.issued.pages:
   _,_,bits=p.metadata(b.gate.policy);ss=list(shape(p.slots,bits))
   if len(ss)<2 or sum(s.mask.bit_count()for s in ss)<16:continue
   old=Layout.from_slots(tuple(ss),p.width,b.gate.policy.seed);G0,gms0=timed(lambda:old.gram(PairCache(0)));f0,b0=full(old,G0);j=next((i for i,s in enumerate(ss)if s.mask.bit_count()>2),None)
   if j is None:continue
   s=ss[j];ss[j]=replace(s,mask=s.mask^(1<<s.indices()[1]));new=Layout.from_slots(tuple(ss),p.width,b.gate.policy.seed);G1,gms1=timed(lambda:new.gram(PairCache(0)));assert any(full_rank_mod(G1,q)for q in PRIMES)
   for name,prev,proof,layout,G,gms in [('delete',f0,b0,new,G1,gms1),('restore',None,None,old,G0,gms0)]:
    if name=='restore':prev,proof=last
    m=overlap(prev.layout,layout,16);assert m is not None;times={k:[]for k in('full','inc')};ret={};info=None
    for _ in range(3):
     for k in rng.sample(['full','inc'],2):
      if k=='full':z,ms=timed(lambda:full(layout,G));ret[k]=z
      else:z,ms=timed(lambda:incremental(prev,proof,layout,G,m));ret[k]=z[:2];info=z[2]
      times[k].append(ms)
    x=nr.integers(-Q//4,Q//4,size=layout.r,dtype=np.int64);y=layout.forward_int(x);raw=y.astype(float)/(Q*np.sqrt(layout.width));cache=IntegerCache(0,0)
    for z,bnd in ret.values():assert bnd.valid(z)and np.array_equal(np.rint((Inverse(z,cache)@raw)*Q).astype(np.int64),x)
    if name=='delete':last=ret['inc']
    out.append(dict(seed=seed,width=layout.width,rank=layout.r,phase=name,gram_ms=gms,times=times,info=info,exact=True));print(seed,layout.width,layout.r,name,round(np.median(times['full']),3),round(np.median(times['inc']),3),info['condition_refresh'],flush=True)
 (P/'numeric_differential.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
