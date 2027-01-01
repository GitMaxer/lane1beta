"""Fresh independent actual pages: exact field and payload decode differential."""
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
import random,json,resource
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy,LATTICE,lattice_unpack
from ..purple_persistent_shared_jan01.body import Body
from ..purple_integer_residual_jan01.decoder import Q
from .decode import decode,words,work_bound
P=Path(__file__).parent
DEV=((26701,48,'repeated',24),(26703,96,'correlated',48),(26707,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def run():
 rows=[]
 for seed,n,regime,c in DEV:
  for carrier in ('flat','geo'):
   o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,carrier,True,lattice_bits=40),4<<20,cache_budget=448<<10 if carrier=='geo'else 0,pair_budget=0,share_metadata=True);rng=random.Random(seed);g=b.gate;x=g.issued
   for p in x.pages:
    ids,levels,bits=p.metadata(g.policy);nactive=sum(bits);base=p.decode(g.policy,x.memory.templates,g.cache);assert base is not None;dec=[];unpack=[]
    for _ in range(5):
     ms={};stats=Counter()
     for m in rng.sample(('ordinary','vector'),2):
      f,ms[m]=timed(lambda:decode(p,g.policy,x.memory.templates,g.cache,stats)if m=='vector'else p.decode(g.policy,x.memory.templates,g.cache));assert f==base
     dec.append(dict(ms=ms,stats=dict(stats)))
     if nactive:
      assert p.mode==LATTICE;size=p.width if carrier=='geo'else 2*nactive;scale=np.sqrt(p.width)if carrier=='geo'else 1.;ms={};out={}
      for m in rng.sample(('ordinary','vector'),2):
       out[m],ms[m]=timed(lambda:words(p.payload,size).astype(float)/(scale*Q)if m=='vector'else lattice_unpack(p.payload,size,scale,40))
      assert np.array_equal(out['ordinary'],out['vector']);unpack.append(ms)
    rows.append(dict(seed=seed,carrier=carrier,width=p.width,facets=len(ids),active=nactive,payload=len(p.payload),dec=dec,unpack=unpack,known_work=work_bound(p,g.policy),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss));print(seed,carrier,p.width,len(ids),nactive,round(median(z['ms']['vector']/z['ms']['ordinary']for z in dec),3),flush=True)
 d=dict(dev=DEV,criterion='same actual page exact all fields; vectorized flat and geometry equally; no held outcome',rows=rows);(P/'development.json').write_text(json.dumps(d,indent=2)+'\n');print('done',len(rows),flush=True)
if __name__=='__main__':run()
