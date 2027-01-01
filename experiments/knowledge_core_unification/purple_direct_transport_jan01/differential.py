"""Fresh actual transport pages: exact V2 digest/direct/bitset differential."""
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
import random,json
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy
from ..purple_vector_lattice_jan01.decode import words
from ..purple_geometric_bitplanes_jan01 import parity
from ..purple_transport_memory_jan01.gate import TransportGate as V1Gate
from .gate import TransportGate
from . import bitset
P=Path(__file__).parent
DEV=((27201,48,'repeated',24),(27203,96,'correlated',48),(27207,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def run():
 rows=[]
 for seed,n,regime,c in DEV:
  for carrier in ('flat','geo'):
   cache=448<<10 if carrier=='geo'else 0;o,*_=make(seed,n,regime,c);pol=Policy(('sense',),seed,carrier,True,lattice_bits=40);g=TransportGate(o,pol,4<<20,'geo'if carrier=='geo'else'generic',cache_budget=cache,pair_budget=0);x=g.issued;rng=random.Random(seed)
   for p in x.pages:
    old=p.restore(pol,x.memory.templates);base=old.decode(pol,x.memory.templates,g.cache);assert base is not None;samples=[];operators=[]
    for _ in range(5):
     ms={};stats={m:Counter()for m in ('strict','dense','bitset')}
     for m in rng.sample(('strict','dense','bitset'),3):
      v,ms[m]=timed(lambda:p.decode_read(pol,x.memory.templates,g.cache,stats[m],m));assert v==base
     if p.kind!='original':assert stats['dense']['direct_digest_verified']==1 and stats['bitset']['direct_digest_verified']==1
     samples.append(dict(ms=ms,stats={m:dict(s)for m,s in stats.items()}))
     if p.kind=='outer3':
      l=p.envelope().layout(pol);y=words(old.payload,p.width);op={}
      for m in rng.sample(('dense','bitset'),2):
       v,op[m]=timed(lambda:bitset.decode_outer(l,p.packet)if m=='bitset'else parity.decode_outer(l,p.packet));assert np.array_equal(v,y)
      operators.append(op)
    rows.append(dict(seed=seed,carrier=carrier,width=p.width,kind=p.kind,samples=samples,operators=operators,payload=len(p.packet),original_payload=p.original_bytes));print(seed,carrier,p.width,p.kind,round(median(z['ms']['dense']/z['ms']['strict']for z in samples),3),round(median(z['ms']['bitset']/z['ms']['strict']for z in samples),3),flush=True)
   o,*_=make(seed,n,regime,c);v=V1Gate(o,pol,4<<20,g.method,cache_budget=cache,pair_budget=0);assert len(v.issued.memory.wire())==len(g.issued.memory.wire())and v.issued.generation==g.issued.generation and v.allocation()['combined']==g.allocation()['combined']
 d=dict(dev=DEV,criterion='same actual Page/packet, exact original seal proof and V2 digest; dense/bitset direct vs strict, original wire size unchanged; no held tune',rows=rows);(P/'development.json').write_text(json.dumps(d,indent=2)+'\n');print('done',len(rows),flush=True)
if __name__=='__main__':run()
