"""Fresh independent actual source page capture and assignment parity."""
from pathlib import Path
from statistics import median
from time import perf_counter
from collections import Counter
import json,random,resource
import numpy as np
from ..purple_integer_issued_query_jan01.world import make
from ..purple_shared_basis_jan01.codec import Policy,capture as flat_capture
from ..purple_integer_residual_jan01.fast_capture import capture as geo_capture
from ..purple_shared_basis_jan01.gate import source
from ..purple_persistent_shared_jan01.body import Body
from .capture import vector_assignment,ordinary_assignment,capture
P=Path(__file__).parent
DEV=((26801,48,'repeated',24),(26803,96,'correlated',48),(26807,128,'unstructured',64))
def timed(fn):t=perf_counter();x=fn();return x,(perf_counter()-t)*1e3
def run():
 rows=[]
 for seed,n,regime,c in DEV:
  for carrier in ('flat','geo'):
   o,*_=make(seed,n,regime,c);b=Body.open(o,Policy(('sense',),seed,carrier,True,lattice_bits=40),4<<20,cache_budget=448<<10 if carrier=='geo'else 0,pair_budget=0,share_metadata=True);rng=random.Random(seed);g=b.gate;x=g.issued;fn=geo_capture if carrier=='geo'else flat_capture
   for p in x.pages:
    fields={s.key:source(o,s.key,s)for s in p.slots};old=p.decode(g.policy,x.memory.templates,g.cache);assert old is not None;assigns=[];captures=[]
    for fmode,fs in [('raw',fields),('numeric',old)]:
     for _ in range(3):
      ms={};stats=Counter();out={}
      for arm in rng.sample(('ordinary','vector'),2):out[arm],ms[arm]=timed(lambda:vector_assignment(p.slots,fs,g.policy,x.memory.templates,stats)if arm=='vector'else ordinary_assignment(p.slots,fs,g.policy,x.memory.templates))
      a,v=out['ordinary'],out['vector'];assert a[:3]==v[:3]and np.array_equal(a[3],v[3])and a[4]==v[4];assigns.append(dict(kind=fmode,ms=ms,stats=dict(stats)))
    for _ in range(3):
     ms={};stats={m:Counter()for m in ('vector','sorted')};vals={}
     for m in rng.sample(('ordinary','vector','sorted'),3):
      vals[m],ms[m]=timed(lambda:fn(p.slots,fields,g.policy,x.memory.templates,g.cache)if m=='ordinary'else capture(p.slots,fields,g.policy,x.memory.templates,g.cache,stats[m],m))
     assert vals['ordinary'] is not None and vals['ordinary']==vals['vector']==vals['sorted'];captures.append(dict(ms=ms,stats={m:dict(v)for m,v in stats.items()}))
    rows.append(dict(seed=seed,carrier=carrier,width=p.width,facets=sum(s.mask.bit_count()for s in p.slots),seal=vals['ordinary'].seal,payload=len(vals['ordinary'].payload),assigns=assigns,captures=captures,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss));print(seed,carrier,p.width,round(median(z['ms']['vector']/z['ms']['ordinary']for z in captures),3),round(median(z['ms']['sorted']/z['ms']['ordinary']for z in captures),3),flush=True)
 d=dict(dev=DEV,criterion='same actual raw source/old numeric assignment and exact captured Page bytes; both carriers same optimization; no held tune',rows=rows);(P/'development.json').write_text(json.dumps(d,indent=2)+'\n');print('done',len(rows),flush=True)
if __name__=='__main__':run()
