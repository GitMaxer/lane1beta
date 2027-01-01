"""Independent development exact native full/changed and Python full/derived."""
from pathlib import Path
from dataclasses import replace
from time import perf_counter
from statistics import median
from hashlib import sha256
import json,random
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_persistent_shared_jan01.body import Body
from ..purple_shared_basis_jan01.codec import Policy,shape
from ..purple_integer_residual_jan01.decoder import Layout
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_incremental_factor_jan01.factor import full,overlap
from ..purple_derived_gram_jan01.gram import issue,derive
from .kernel import full_native,derived_native,status
P=Path(__file__).parent
DEV=((26211,48,'repeated',24),(26213,96,'correlated',48),(26217,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def run():
 rows=[]
 for seed,n,regime,c in DEV:
  o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,'geo',True,lattice_bits=40),4<<20,cache_budget=448<<10,pair_budget=96<<10);rng=random.Random(seed)
  for p in b.gate.issued.pages:
   _,_,bits=p.metadata(b.gate.policy);ss=list(shape(p.slots,bits))
   if len(ss)<2 or sum(s.mask.bit_count()for s in ss)<16:continue
   old=Layout.from_slots(tuple(ss),p.width,b.gate.policy.seed);G0=old.gram(PairCache(0));f0,b0=full(old,G0);z0=issue(f0,b0,G0);j=next((i for i,s in enumerate(ss)if s.mask.bit_count()>2),None)
   if j is None:continue
   s=ss[j];ss[j]=replace(s,mask=s.mask^(1<<s.indices()[1]));new=Layout.from_slots(tuple(ss),p.width,b.gate.policy.seed);G1=new.gram(PairCache(0))
   for name,f,bnd,z,l,G in [('delete',f0,b0,z0,new,G1),('restore',None,None,None,old,G0)]:
    if name=='restore':f,bnd,z=last
    m=overlap(f.layout,l,16);assert m is not None;times={k:[]for k in('python_full','python_derived','native_full','native_derived')};info={}
    for _ in range(3):
     for k in rng.sample(list(times),len(times)):
      if k=='python_full':g,ms=timed(lambda:l.gram(PairCache(0)))
      elif k=='python_derived':(g,inf),ms=timed(lambda:derive(f,bnd,z,l,m,PairCache(0)));info[k]=inf
      elif k=='native_full':(g,inf),ms=timed(lambda:full_native(l));info[k]=inf
      else:(g,inf),ms=timed(lambda:derived_native(f,bnd,z,l,m));info[k]=inf
      assert np.array_equal(g,G);times[k].append(ms)
    if name=='delete':newf,newb=full(l,G);last=(newf,newb,issue(newf,newb,G,'derived',z.gram_sha))
    rows.append(dict(seed=seed,width=l.width,rank=l.r,phase=name,times=times,info=info,exact=True));print(seed,l.width,l.r,name,{k:round(median(v),3)for k,v in times.items()},flush=True)
 groups=[];eligible=[]
 for w in(256,512):
  for phase in('delete','restore'):
   a=[r for r in rows if r['width']==w and r['phase']==phase];
   if not a:continue
   ratio=median(median(r['times']['native_derived'])/median(r['times']['native_full'])for r in a);speed=median(median(r['times']['native_full'])/median(r['times']['python_full'])for r in a);ok=len(a)>=2 and all(r['exact']for r in a)and ratio<=.90;groups.append(dict(width=w,phase=phase,layouts=len(a),derived_native_ratio=ratio,native_python_ratio=speed,eligible=ok));
   if ok:eligible.append((w,phase))
 d=dict(dev=DEV,criterion='>=2 independent exact numeric development layouts; median native derived/native full ratio<=.90, else native full; unseen mixed native full; no held retune',groups=groups,eligible=eligible,rows=rows,native=status());raw=json.dumps(d,indent=2)+'\n';(P/'dev_policy.json').write_text(raw);print('frozen',sha256(raw.encode()).hexdigest(),groups,flush=True)
if __name__=='__main__':run()
