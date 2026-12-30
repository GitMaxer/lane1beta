"""Bounded local acquisition dose allocation; training-only forecast.
No native W edit, no readout override, no held labels.
"""
import numpy as np
def margin(s,t):
 r=s.copy();r[t]=-np.inf;return float(s[t]-r.max())
def forecast(s,t,norm_sq,gain,cap=2):
 """Ideal fixed-feature source-only own rank-one CE, no cross-source effects."""
 s=np.asarray(s,np.float64).copy()
 if s.ndim!=1 or not np.isfinite(s).all()or not 0<=t<len(s)or not np.isfinite(norm_sq)or norm_sq<=0 or not np.isfinite(gain)or gain<=0 or cap!=2:raise ValueError("actual source probe and gain")
 out=[margin(s,t)]
 for _ in range(cap):
  e=np.exp(s-s.max());e=-e/e.sum();e[t]+=1.
  s+=gain*norm_sq*e;out.append(margin(s,t))
 return out
def allocate(records,budget=9,cap=2,floor=.05):
 """Exact DP over small bounded per-context quota.
 Each record supplies only source training probe predicted m0,m1,m2.
 First maximize newly crossing floor, then deficit reduction, then
 fewer unnecessary lessons on sources already above floor.
 """
 if len(records)!=9 or budget!=9 or cap!=2 or len(set(records))!=9 or not np.isfinite(floor):raise ValueError("fixed nine-source context and quota")
 keys=sorted(records);states={0:((0,0.,0),())}
 for sid in keys:
  m=np.asarray(records[sid],np.float64)
  if m.shape!=(3,)or not np.isfinite(m).all()or np.any(np.diff(m)<-1e-10):raise ValueError("finite monotone local score forecast")
  new={}
  for used,(val,counts)in states.items():
   for n in range(3):
    if used+n>budget:continue
    a=int(m[0]<floor and m[n]>=floor);b=float(max(0.,floor-m[0])-max(0.,floor-m[n]));c=-n if m[0]>=floor else 0
    q=(val[0]+a,val[1]+b,val[2]+c);v=(q,counts+(n,))
    if used+n not in new or v>new[used+n]:new[used+n]=v
  states=new
 value,n=states[budget];return dict(counts=dict(zip(keys,n)),objective=list(value),execution_permitted=False)
