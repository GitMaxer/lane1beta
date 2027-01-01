"""Independent preregistered page hot-set capacity, exact source unchanged.
Fixed 1/2/3/4/8 and skewed8, no held policy tuning. Same actual cap factorial.
"""
from pathlib import Path
from collections import Counter
from time import perf_counter
import json,sys,random
from ..purple_pooled_geometry_jan01.read import cheap_meta
from ..purple_persistent_shared_jan01.certificate import validate_issue
from ..purple_krylov_residual_jan01.rank_audit import audit_current
from ..purple_derived_gram_jan01.audit import verify as audit_gram
from .audit import verify as audit_packed
from .benchmark import Arm,equal,PACKED
P=Path(__file__).parent
MODES=('stock_flat','normal_full','native_full',*PACKED)
HELD=((26351,48,'repeated',24),(26353,96,'correlated',48),(26357,128,'unstructured',64))
def run(seed,n,regime,c):
 arms={m:Arm(m,seed,n,regime,c)for m in MODES};ref=arms['normal_full'];rng=random.Random(seed);assert all(x.owner.dumps()==ref.owner.dumps()and x.g.issued.source_seal==ref.g.issued.source_seal for x in arms.values());x=ref.g.issued;validate_issue(x);rank=audit_current(x,set());pages=sorted(x.pages,key=lambda p:(-cheap_meta(p,x.memory.policy,tuple(s.key for s in p.slots)).r,p.seal));hot=[p.slots[0].key for p in pages[:8]];stages=[]
 for name,size in [('hot1',1),('hot2',2),('hot3',3),('hot4',4),('hot8',8),('skewed8',8)]:
  k=hot[:size];
  if name=='skewed8':queries=[(rng.choice(k[:min(2,len(k))]if rng.random()<.8 else k),)for _ in range(64)]
  else:queries=[(k[i%len(k)],)for i in range(64)]
  for a in arms.values():a.cold()
  prior={m:dict(a.g.cache.stats)for m,a in arms.items()if hasattr(a.g,'cache')};times=Counter();pos=0
  for ks in queries:
   out={}
   for m in rng.sample(list(MODES),len(MODES)):
    t=perf_counter();out[m]=arms[m].read(ks);times[m]+=(perf_counter()-t)*1e3
   pos+=equal(arms,out,ks)
  assert pos==len(queries)and x.current();al={m:a.allocation()for m,a in arms.items()};delta={m:{k:v-prior[m].get(k,0)for k,v in a.g.cache.stats.items()}for m,a in arms.items()if m in prior};stages.append(dict(phase=name,hot_set=len(k),calls=len(queries),positive=pos,ms=dict(times),delta=delta,allocation=al));print(seed,name,len(k),{m:round(v,1)for m,v in times.items()},{m:(delta[m].get('hits',0),delta[m].get('builds',0))for m in PACKED},flush=True)
 audits={m:(audit_packed(arms[m].evidence)if m in PACKED else audit_gram(arms[m].evidence))for m in ('native_full',*PACKED)};assert all(audits[m]['verified']==len(arms[m].evidence)for m in audits);return dict(seed=seed,n=n,regime=regime,context_size=c,status='complete',preregistered='hot high-rank page sets 1/2/3/4/8 cyclic and skewed8 (80% first2) each 64 calls, cold start; same factorial, no source changes or held tuning',rank_audit=rank,stages=stages,witnesses={m:arms[m].evidence for m in audits},audits=audits)
if __name__=='__main__':
 seed=int(sys.argv[1]);n=int(sys.argv[2]);regime=sys.argv[3];c=int(sys.argv[4]);d=run(seed,n,regime,c);(P/f'capacity_{seed}.json').write_text(json.dumps(d,indent=2)+'\n');print('done',seed,flush=True)
