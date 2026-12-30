"""R14 API boundary counterexample: post-retraction stale gate alone
does NOT carry revocation state; diagnostic only, never native."""
from pathlib import Path
import numpy as np,json
import conditional_transition_authority as R
seed=6599;world="context";rows=R.generate(seed,world);capture={}
def emit(r):
 if r["kind"]=="frozen_gate":capture["gate"]=r
try:R.run(seed,world,rows,emit)
except RuntimeError as err:assert str(err)=="exact retained unaffected source hypothesis"
g=capture["gate"];fit=[r for r in rows if r["split"]=="fit"];held=[r for r in rows if r["split"]=="held"]
m=R.Model("learned",seed+100,fit);z=g["models"]["learned"];m.support=np.asarray(z["support"]);m.v=np.asarray(z["weights"]);m.v[0].fill(0.)
n=bad=0;confs=[];mins=[]
for r in held:
 x,f=R.source_view(r["first"])
 if R.from_factor(f,g["gate"])!=0:continue
 h,auth,b=R.dist_for("learned",m,r["first"],g["gate"],g["prior"])
 _,_,top,conf=R.proper(h,g["epsilon"]["learned"],R.tuple_index(r["y"]))
 accepted=auth and g["qualified"]["learned"] and conf>=.9
 n+=accepted;bad+=accepted and top!=R.tuple_index(r["y"]);confs.append(conf)
 mins.append(float(np.min(np.abs(m.hypotheses(x)[0]))))
assert n==bad==64 and all(v==0 for v in mins)
print(json.dumps(dict(scope="unsafe direct API with retained stale gate after bank0 zero; sanctioned audit manually refuses",seed=seed,world=world,revoked_rows=64,stale_authorized=n,stale_wrong=bad,confidence=min(confs),min_margin=min(mins)),sort_keys=True))
