"""Detached R14 revocable query overhead, same exact qualified synthetic model.
No external source ledger lookup measured, no native or training claim."""
import time,json,numpy as np
from source_protocol_common import canonical
from conditional_transition_authority import *
from revocable_qualification import *
import conditional_transition_authority as R
seed=6599;rows=R.generate(seed,"context");fit=[r for r in rows if r["split"]=="fit"];held=[r for r in rows if r["split"]=="held"];capture={}
def emit(r):
 if r["kind"]=="frozen_gate":capture["gate"]=r
try:R.run(seed,"context",rows,emit)
except RuntimeError as err:assert str(err)=="exact retained unaffected source hypothesis"
g=capture["gate"];m=R.Model("learned",seed+100,fit);z=g["models"]["learned"];m.support=np.asarray(z["support"]);m.v=np.asarray(z["weights"])
gate=g["gate"];eps=g["epsilon"]["learned"];prior=tuple(g["prior"]);lineage=hashlib.sha256(b"synthetic qualified context").hexdigest()
pins=tuple(hashlib.sha256(canonical(sorted(r["id"]for r in fit if R.branch_from_observation(r)==b)).encode()).hexdigest()for b in (0,1))
s=SourceVersion(lineage,0,pins,qualification_pin(lineage,0,pins,model_pin(m),gate["factor"],gate["polarity"],eps,prior,(True,True)))
b=bind(m,s,gate,eps,prior,(True,True));raw=[r["first"]for r in held];w=[QueryWitness(lineage,0,raw_pin(x))for x in raw]
def original():
 out=[]
 for x in raw:
  h,a,k=R.dist_for("learned",m,x,gate,prior);c=eps/256.+(1-eps)*max(h.values());out.append(({k:v for k,v in h.items()if v>0},a and c>=.9,c))
 return out
def wrapped():
 out=[]
 for x,y in zip(raw,w):
  v=query(m,b,s,y,x);out.append((v["distribution"],v["authority"],v["confidence"]))
 return out
a=original();assert wrapped()==a
pairs=[]
for i in range(7):
 vals={}
 for name,fn in (("original",original),("wrapper",wrapped))if i%2==0 else(("wrapper",wrapped),("original",original)):
  st=time.perf_counter_ns()
  for _ in range(10):v=fn()
  assert v==a;vals[name]=(time.perf_counter_ns()-st)/1280/1000
 pairs.append(vals)
print(json.dumps(dict(scope="CPU detached one query at a time; current source/witness prebuilt; no source ledger lookup; include validation/hash/probability output",
  queries_per_repeat=1280,repeats=7,exact_outputs=True,median_us={k:float(np.median([r[k]for r in pairs]))for k in pairs[0]},pairs=pairs),sort_keys=True))
