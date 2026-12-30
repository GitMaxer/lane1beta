"""Bounded reduced-span support optimization, peer full-vocab safety cert required."""
import math
import numpy as np
from scipy.optimize import minimize,LinearConstraint
from osc_recognition import require

def max_support(A,l,u,x,start):
 A=np.asarray(A,dtype=np.float64);x=np.asarray(x,dtype=np.float64);start=np.asarray(start,dtype=np.float64);R=float(np.linalg.norm(x));require(A.ndim==2 and A.shape[1]==len(x)and len(A)<=128 and x.shape==start.shape and R>0 and np.isfinite(A).all()and np.isfinite(x).all()and np.isfinite(start).all(),'bounded slab geometry');l=np.asarray(l,dtype=np.float64);u=np.asarray(u,dtype=np.float64);require(l.shape==u.shape==(len(A),)and np.all(l<=0)and np.all(u>=0),'feasible zero slabs')
 if not len(A):return x.copy(),dict(status='unconstrained',rank=0,iterations=0)
 _,s,v=np.linalg.svd(A,full_matrices=False);rank=int((s>max(1e-13,s[0]*1e-12)).sum());Q=v[:rank].T;B=A@Q;p0=Q.T@x;r=x-Q@p0;nr=float(np.linalg.norm(r));pstart=Q.T@start
 def obj(p):rem=max(0.,R*R-float(p@p));return -float(p0@p)-nr*math.sqrt(rem)
 def jac(p):rem=max(1e-24,R*R-float(p@p));return -p0+nr*p/math.sqrt(rem)
 if rank==0:return x.copy(),dict(status='zero_rank',rank=0,iterations=0)
 con=[LinearConstraint(B,l,u),{'type':'ineq','fun':lambda p:R*R-float(p@p),'jac':lambda p:-2*p}]
 z=minimize(obj,pstart,jac=jac,method='SLSQP',constraints=con,options=dict(maxiter=128,ftol=1e-12,disp=False));p=z.x
 if not np.isfinite(p).all()or float(p@p)>R*R+1e-8:return start.copy(),dict(status='solver_fallback',rank=rank,iterations=int(z.nit))
 y=Q@p
 if nr>1e-12:y+=r*(math.sqrt(max(0.,R*R-float(p@p)))/nr)
 lo=A@y;ok=bool(np.all(lo>=l-1e-8)and np.all(lo<=u+1e-8)and np.linalg.norm(y)<=R*(1+1e-8)and x@y>=x@start-1e-10)
 return (y if ok else start.copy()),dict(status='solved'if ok and z.success else'certifiable_candidate'if ok else'fallback',rank=rank,iterations=int(z.nit),solver_success=bool(z.success))
