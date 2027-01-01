"""Matched same actual 512D issued source/page cold Gauss inverse vs selected LU.
Policy already frozen; distinct engineering microbenchmark, not calibration.
"""
from pathlib import Path
from time import perf_counter
import json,random,statistics
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy as MPolicy
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_selective_integer_jan01.read import SelectiveReader
from .read import AdaptiveReader,Policy,geometry_shape

def run(seed=25519):
 b,*_=make(seed,96,'unstructured',48);a=Body.open(b,MPolicy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=224<<10,pair_budget=64<<10,share_metadata=True);x=a.gate.issued;p=max(x.pages,key=lambda p:(p.width,sum(p.metadata(x.memory.policy)[2])));k=(min(p.slots,key=lambda s:len(s.indices())).key,);l,co=geometry_shape(p,x.memory.policy,k);assert l is not None;truth=x.read_batch(k);rng=random.Random(seed);rows=[]
 for _ in range(3):
  for mode in rng.sample(('gauss_adjoint','gauss_dual','lu_rows','full_authorized'),4):
   gc=a.gate.cache;gc.entries.clear();gc.bytes=0;gc.pairs.entries.clear();gc.pairs.bytes=0
   if mode.startswith('gauss'):r=SelectiveReader(a.gate,224<<10,'dual'if mode.endswith('dual')else'adjoint',fallback=False);read=lambda:r.read_batch(x,k)
   elif mode=='lu_rows':r=AdaptiveReader(a.gate,Policy(()));read=lambda:r.read_batch(x,k,force='row')
   else:r=None;read=lambda:(validate_issue(x),x.read_batch(k))[1]
   t=perf_counter();assert read()==truth;c=(perf_counter()-t)*1e3;t=perf_counter()
   for _ in range(10):assert read()==truth
   hot=(perf_counter()-t)*1e3;rows.append(dict(mode=mode,cold_ms=c,hot10_ms=hot,cache=r.accounting()if r else gc.accounting()));del r,read
 return dict(seed=seed,r=l.r,k=len(co),width=p.width,rows=rows)
if __name__=='__main__':
 x=run();Path(__file__).with_name('cold_ablation.json').write_text(json.dumps(x,indent=2)+'\n');print(x['r'],x['k'],[(m,round(statistics.median(r['cold_ms']for r in x['rows']if r['mode']==m),2),round(statistics.median(r['hot10_ms']for r in x['rows']if r['mode']==m),2))for m in ('gauss_adjoint','gauss_dual','lu_rows','full_authorized')],flush=True)
