"""Fresh actual source receipt differential and independent adversarial grid."""
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
import random,json
import numpy as np
from ..hkb.joint import factual
from ..hkb.superposition import _probe
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy,canonical
from ..purple_shared_basis_jan01.gate import match
from ..purple_persistent_shared_jan01.body import Body
from .proof import canonical_rows,match_vector,proof,Q
P=Path(__file__).parent
DEV=((26901,48,'repeated',24),(26903,96,'correlated',48),(26907,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def synthetic():
 rng=np.random.default_rng(26900);policy=Policy(('sense',),26900,'flat',True,lattice_bits=40);data=[]
 # 32,768 random, 32,768 edge-biased, 32,768 near half boundaries.
 for kind in ('random','edge','half'):
  counts=Counter();times=Counter()
  for j in range(512):
   if kind=='random':
    p=rng.random((64,3));p/=p.sum(axis=1)[:,None]
   elif kind=='edge':p=rng.dirichlet([.25,.25,.25],64)
   else:
    k=rng.integers(1,Q//4,64,dtype=np.int64);a=(k.astype(float)+.5)/Q;shift=rng.choice([-1,0,1],64);a=np.where(shift<0,np.nextafter(a,0.),np.where(shift>0,np.nextafter(a,1.),a));b=rng.random(64)*(1-a);p=np.column_stack((a,b,1-a-b))
   rows=tuple((i,i,tuple(w))for i,w in enumerate(p));a,t=timed(lambda:canonical_rows(rows,policy,counts));b,u=timed(lambda:tuple((i,l,canonical(v,policy))for i,l,v in rows));assert a==b;times['vector']+=t;times['ordinary']+=u
  data.append(dict(kind=kind,rows=512*64,ms=dict(times),stats=dict(counts)));print(kind,dict(times),dict(counts),flush=True)
 return data
def run():
 rows=[]
 for seed,n,regime,c in DEV:
  for carrier in ('flat','geo'):
   o,*_=make(seed,n,regime,c);body=Body.open(o,Policy(('sense',),seed,carrier,True,lattice_bits=40),4<<20,cache_budget=448<<10 if carrier=='geo'else 0,pair_budget=0,share_metadata=True);rng=random.Random(seed);g=body.gate;x=g.issued
   for p in x.pages:
    fs=p.decode(g.policy,x.memory.templates,g.cache);assert fs is not None
    for s in p.slots:
     f=fs[s.key];actual=factual(o,_probe(s.key));source=actual.paired;assert source.rows and actual.evidence.status=='observed';samples=[]
     for _ in range(3):
      ms={};stats=Counter()
      for m in rng.sample(('ordinary','vector'),2):
       v,ms[m]=timed(lambda:match_vector(f,source,g.policy,stats)if m=='vector'else match(f,source,g.policy));assert v
      pm={};pstats=Counter();vals={}
      for m in rng.sample(('ordinary','vector'),2):vals[m],pm[m]=timed(lambda:proof(x,s,f,pstats,m))
      assert vals['ordinary'].paired.rows==vals['vector'].paired.rows==source.rows; samples.append(dict(match_ms=ms,proof_ms=pm,stats=dict(stats),proof_stats=dict(pstats)))
     rows.append(dict(seed=seed,carrier=carrier,facets=len(source.rows),samples=samples))
   print(seed,carrier,len(x.memory._index),'exact',flush=True)
 d=dict(dev=DEV,criterion='exact source receipt and canonical tuple differential; all actual source rows and independent random/edge/half-boundary cases; no held tune',rows=rows,synthetic=synthetic());(P/'development.json').write_text(json.dumps(d,indent=2)+'\n');print('done',len(rows),flush=True)
if __name__=='__main__':run()
