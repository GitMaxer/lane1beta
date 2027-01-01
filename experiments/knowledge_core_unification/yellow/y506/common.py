"""Common attainable exact dyadic dose for two fixed target fields on the
same CURRENT own base. No opposite-arm state, no future event. Physical
qualification remains separate. Nominal deviation explicitly bounded.
"""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y505.lattice import exact,pair,hash_array,digest

def options(x,q,radius,coordinate_bound,state_limit):
 ids=np.flatnonzero(q>0);dp={F(0):(F(0),(),())}
 for i in ids:
  center=np.float32(x[i]+q[i]);lo=hi=center;choices={0:center}
  for k in range(1,radius+1):
   lo=np.nextafter(lo,np.float32(-np.inf));hi=np.nextafter(hi,np.float32(np.inf));choices[-k]=lo;choices[k]=hi
  cand=[]
  for k,v in sorted(choices.items()):
   if not np.isfinite(v):continue
   d=exact(v)-exact(x[i]);e=d-exact(q[i])
   if d>0 and abs(e)<=coordinate_bound:cand.append((k,v,e))
  nxt={}
  for s,(cost,seq,values) in dp.items():
   for k,v,e in cand:
    key=s+e;c=(cost+e*e,seq+(k,),values+(v,))
    if key not in nxt or c[:2]<nxt[key][:2]:nxt[key]=c
    if len(nxt)>state_limit:return ids,None
  dp=nxt
  if not dp:break
 return ids,dp

def common(base,correct,sham,*,radius=4,coordinate_limit=2e-7,total_limit=1e-7,state_limit=100000):
 x=np.asarray(base);a=np.asarray(correct);b=np.asarray(sham)
 if any(z.dtype!=np.float32 or z.size!=x.size or not np.isfinite(z).all() for z in (x,a,b)) or np.any(a<0) or np.any(b<0) or not np.array_equal(a.ravel()>0,b.ravel()>0):raise ValueError('same finite current support and FP32 target fields')
 if type(radius) is not int or not 1<=radius<=8 or not 0<coordinate_limit<=2e-7 or not 0<total_limit<=1e-7 or type(state_limit) is not int or not 1<=state_limit<=100000:raise ValueError('a priori fixed bounded lattice')
 xx=x.ravel();aa=a.ravel();bb=b.ravel();nominal=sum(map(exact,aa),F(0))
 if nominal!=sum(map(exact,bb),F(0)) or np.count_nonzero(aa)>14:raise ValueError('equal nominal exact target, bounded support')
 ids,A=options(xx,aa,radius,exact(coordinate_limit),state_limit);_,B=options(xx,bb,radius,exact(coordinate_limit),state_limit)
 common_errors=[] if A is None or B is None else [e for e in A.keys()&B.keys() if abs(e)<=exact(total_limit)]
 ya=xx.copy();yb=xx.copy()
 if common_errors:
  e=min(common_errors,key=lambda v:(abs(v),A[v][0]+B[v][0],v,A[v][1],B[v][1]));ya[ids]=A[e][2];yb[ids]=B[e][2];status='exact_common'
 else:e=None;status='bounded_refusal' if A is None or B is None else 'no_common_attainable'
 da=[exact(v)-exact(p) for p,v in zip(xx,ya)];db=[exact(v)-exact(p) for p,v in zip(xx,yb)];actual=sum(da,F(0));assert actual==sum(db,F(0))
 if e is not None:assert actual==nominal+e
 rec=dict(status=status,base_sha=hash_array(xx),correct_target_sha=hash_array(aa),sham_target_sha=hash_array(bb),correct_input_sha=hash_array(ya),sham_input_sha=hash_array(yb),nominal=pair(nominal),actual=pair(actual),nominal_error=pair(actual-nominal),correct_exact_deltas=[pair(v) for v in da],sham_exact_deltas=[pair(v) for v in db],common_support=ids.tolist(),radius=radius,coordinate_limit=coordinate_limit,total_limit=total_limit,states=(len(A) if A is not None else None,len(B) if B is not None else None))
 return ya.reshape(x.shape),yb.reshape(x.shape),dict(rec,sha=digest(rec))
