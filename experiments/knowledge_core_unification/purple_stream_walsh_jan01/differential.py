"""Fresh independent actual layouts, random/extreme exact differential."""
from pathlib import Path
from statistics import median
from time import perf_counter
from collections import Counter
from types import SimpleNamespace
import json,random,resource
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_persistent_shared_jan01.body import Body
from ..purple_shared_basis_jan01.codec import Policy,shape
from ..purple_integer_residual_jan01.decoder import Layout,Inverse,IntegerCache,Q
from ..purple_selective_integer_jan01.read import spectrum
from ..purple_native_gram_jan01.kernel import full_native
from ..purple_incremental_factor_jan01.factor import full
from ..purple_packed_factor_jan01.factor import pack
from ..purple_packed_factor_jan01.inverse import Candidate as PythonCandidate
from .kernel import Kernel,status
from .inverse import Candidate
P=Path(__file__).parent
DEV=((26501,48,'repeated',24),(26503,96,'correlated',48),(26507,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def run():
 rows=[]
 for seed,n,regime,c in DEV:
  o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=0);rng=random.Random(seed);nrng=np.random.default_rng(seed)
  for p in b.gate.issued.pages:
   _,_,bits=p.metadata(b.gate.policy);ss=shape(p.slots,bits)
   if not ss:continue
   l=Layout.from_slots(ss,p.width,b.gate.policy.seed);g,_=full_native(l);f,bd=full(l,g);y=spectrum(p,l);raw=y.astype(float)/(Q*np.sqrt(l.width));ref=Inverse(f,IntegerCache(0,0))@raw;k=Kernel(l);ops=[]
   vectors=[(np.zeros(l.r,dtype=np.int64),np.zeros(l.width,dtype=np.int64)),(np.full(l.r,Q,dtype=np.int64),np.full(l.width,4*l.n*Q,dtype=np.int64)),(np.full(l.r,-Q,dtype=np.int64),np.full(l.width,-4*l.n*Q,dtype=np.int64)),(np.rint(ref*Q).astype(np.int64),y)]
   vectors.extend((nrng.integers(-Q,Q+1,l.r,dtype=np.int64),nrng.integers(-4*l.n*Q,4*l.n*Q+1,l.width,dtype=np.int64))for _ in range(8))
   for x,v in vectors:
    for name,val in [('forward',x),('adjoint',v)]:
     py=getattr(l,name+'_int');native=getattr(k,name);order=rng.sample(('python','stream'),2);vals={};ms={}
     for m in order:vals[m],ms[m]=timed(lambda:py(val)if m=='python'else native(val))
     assert np.array_equal(vals['python'],vals['stream']);ops.append(dict(kind=name,ms=ms))
   factors={q:pack(f,bd,g,q)for q in(32,64)};solves=[]
   for _ in range(5):
    for q in rng.sample([32,64],2):
     stats={m:Counter()for m in ('python','stream')};ms={}
     for m in rng.sample(['python','stream'],2):
      cache=SimpleNamespace(stats=stats[m],manager=SimpleNamespace(active_work=0),work=32<<20);z=factors[q];a,ms[m]=timed(lambda:Candidate(z,cache)@raw if m=='stream' else PythonCandidate(z,cache)@raw);assert np.array_equal(a,ref)
     assert stats['stream']['stream_independent_proofs']==1;solves.append(dict(precision=q,ms=ms,stats={m:dict(s)for m,s in stats.items()}))
   rows.append(dict(seed=seed,width=l.width,rank=l.r,slots=len(l.keys),ops=ops,solves=solves,marshal_ms=k.marshal_ns/1e6,native_work=k.work(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss));print(seed,l.width,l.r,round(median(z['ms']['stream']/z['ms']['python']for z in ops),3),round(median(z['ms']['stream']/z['ms']['python']for z in solves),3),k.work(),flush=True)
 d=dict(dev=DEV,criterion='fixed candidate mode and precision factorial; exact Python independent final proof always; no held outcome',rows=rows,native=status());(P/'development.json').write_text(json.dumps(d,indent=2)+'\n');print('done',len(rows),flush=True)
if __name__=='__main__':run()
