"""Source-only bounded concave max-min scalar projection."""
import numpy as np
def req(v,m):
 if not v:raise ValueError(m)
def maximize(g,s):
 g=np.asarray(g,np.float64);s=np.asarray(s,np.float64)
 req(g.ndim==1 and s.shape==g.shape and 1<=len(g)<=65536 and np.isfinite(g).all()and np.isfinite(s).all(),"bounded finite full rivals")
 def at(a):
  v=g+a*s;j=int(v.argmin());return float(v[j]),float(s[j])
 lo,hi=0.,1.;candidates=[0.,1.]
 for _ in range(52):
  a=(lo+hi)*.5
  if a==lo or a==hi:break
  v,d=at(a)
  if d>0:lo=a
  elif d<0:hi=a
  else:
   lo=hi=a;break
 candidates.extend((lo,hi,(lo+hi)*.5))
 vals=[at(a)[0]for a in candidates];best=max(vals)
 # Choose an original candidate, rather than unstable extrapolation.
 a=min(x for x,v in zip(candidates,vals)if v>=best-1e-12)
 val=at(a)[0]
 ub=best+(hi-lo)*float(np.max(np.abs(s)))+2e-12
 req(0<=a<=1 and np.isfinite(ub)and ub-val<=1e-8,"bounded optimum interval")
 return a,val,ub
