"""One-angle closed-form Pareto refinement of observed STOP residual."""
import math
import numpy as np
def rotate(H,S,z,x,own,fraction=.99):
 _,sv,V=np.linalg.svd(H,full_matrices=False)
 rank=int((sv>1e-10*max(1.,sv[0])).sum());B=V[:rank]
 proj=lambda v:v-B.T@(B@v)
 r=.75*proj(z);rad=float(np.linalg.norm(r));teacher=float(x@r)
 q0=.25*z
 if own is None or rad<1e-12 or teacher<=0:return r,dict(status="no_own_or_progress",angle=0.,rank=rank)
 u=r/rad;v=proj(S[own]);a=float(v@u);v-=u*a;nv=float(np.linalg.norm(v))
 if nv<1e-12:return r,dict(status="no_tangent",angle=0.,rank=rank)
 v/=nv
 # Projection changes: rad*sin(theta)*(b-a*tan(theta/2)).
 # This is exact for positive theta. At theta=0 all constraints tie.
 # Teacher dot along angle may not exactly parallel original z;
 # verify its actual component and use independent bound below.
 aa=S@u;bb=S@v;lo=0.;hi=math.acos(fraction)
 for c,d in zip(aa,bb):
  if abs(c)<1e-13:
   if d < -1e-13:hi=0.
  elif c>0:
   hi=min(hi,2*math.atan(max(0.,d/c)))
   if d<0:hi=0.
  elif d<0:lo=max(lo,2*math.atan(d/c))
 # Teacher constraint x dot candidate >= fraction*x dot r.
 # theta<=acos(fraction) suffices only when x@v>=0;
 # otherwise tighten by solving cos(theta)+k*sin(theta)>=fraction.
 xu=float(x@u);xv=float(x@v)
 if xu<=0:hi=0.
 elif xv<0:
  k=xv/xu;hi=min(hi,math.atan(k)+math.acos(fraction/math.hypot(1.,k)))
 cap=min(hi,math.atan2(nv,a))
 if cap<lo or cap<=1e-12:return r,dict(status="no_feasible_angle",angle=0.,rank=rank)
 candidate=rad*(u*math.cos(cap)+v*math.sin(cap))
 if np.min(S@(candidate-r))< -1e-10 or x@candidate <fraction*teacher-1e-10 or np.max(np.abs(H@candidate))>1e-8 or np.linalg.norm(q0+candidate)>np.linalg.norm(z)+1e-8:
  return r,dict(status="numeric_fallback",angle=0.,rank=rank)
 return candidate,dict(status="improved",angle=cap,rank=rank)
