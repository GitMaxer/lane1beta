"""Bounded acquisition-maximizing search within exact old-source slabs.
No live write or target authority. Feasible lower bound, not universal optimum.
"""
import numpy as np
from slab import project
def acquire(x,X,lo,hi,*,max_scale=64.,bisection=18):
 x=np.asarray(x,np.float64);X=np.asarray(X,np.float64);lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64)
 if not np.isfinite(max_scale) or not 1<=max_scale<=64 or not 1<=bisection<=24:raise ValueError("bounded trust search")
 R=float(np.linalg.norm(x));base,ray,meta=project(x,X,lo,hi)
 if R==0:return base,dict(candidate_count=1,scale=1.,fallback_count=int(meta["fallback"]),base_dot=0.,best_dot=0.,radius=R,norm=0.)
 best=base.copy();best_gain=float(x@best);best_scale=1.;count=1;fallbacks=int(meta["fallback"])
 def test(s):
  nonlocal best,best_gain,best_scale,count,fallbacks
  z,_,receipt=project(s*x,X,lo,hi);count+=1;fallbacks+=int(receipt["fallback"])
  n=float(np.linalg.norm(z));within=n<=R+1e-10
  # Origin-feasible slabs: uniform reduction preserves feasibility.
  q=z if within else z*(R/max(n,1e-300));a=X@q
  valid=bool(np.all(a>=lo-1e-8)and np.all(a<=hi+1e-8)and np.linalg.norm(q)<=R+1e-8)
  gain=float(x@q)
  if valid and gain>best_gain+1e-12:best=q.copy();best_gain=gain;best_scale=s
  return within
 # exact projection norms are monotone in scale; approximate solver can
 # fail, so this is a bounded search, not an optimality certificate.
 a=1.;b=2.
 while b<=max_scale:
  if not test(b):break
  a=b;b*=2.
 if b>max_scale:b=max_scale;test(b)
 elif a<b:
  for _ in range(bisection):
   m=(a+b)/2
   if test(m):a=m
   else:b=m
 a0=X@best
 assert np.all(a0>=lo-1e-8)and np.all(a0<=hi+1e-8)and np.linalg.norm(best)<=R+1e-8 and best_gain>=float(x@base)-1e-12
 return best,dict(candidate_count=count,scale=best_scale,fallback_count=fallbacks,base_dot=float(x@base),best_dot=best_gain,radius=R,norm=float(np.linalg.norm(best)),execution_permitted=False)
