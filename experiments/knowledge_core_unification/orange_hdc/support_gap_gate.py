"""Conservative support upper bound for bounded rank-one slab direction."""
import numpy as np
from scipy.optimize import nnls
from osc_recognition import require

def upper(A,l,u,x,y,active_tol=1e-5):
 A=np.asarray(A,dtype=np.float64);l=np.asarray(l,dtype=np.float64);u=np.asarray(u,dtype=np.float64);x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64);R=float(np.linalg.norm(x));require(A.ndim==2 and A.shape[1]==len(x)and len(A)<=128 and l.shape==u.shape==(len(A),)and x.shape==y.shape and np.isfinite(A).all()and np.isfinite(x).all()and np.isfinite(y).all()and R>0 and np.all(l<=0)and np.all(u>=0),'bounded feasible slab geometry');base=1.+1e-10;dot=A@y;tol=active_tol*max(1.,R);require(np.all(dot>=l-tol)and np.all(dot<=u+tol)and np.linalg.norm(y)<=R*(1+1e-6),'certified represented baseline')
 normals=[];bounds=[]
 for i in range(len(A)):
  if np.isfinite(u[i])and u[i]-dot[i]<=tol:normals.append(A[i]);bounds.append(u[i])
  if np.isfinite(l[i])and dot[i]-l[i]<=tol:normals.append(-A[i]);bounds.append(-l[i])
 if not normals:return base,dict(active=0,status='trivial')
 N=np.stack(normals,axis=1);b=np.asarray(bounds,dtype=np.float64);nr=float(np.linalg.norm(y));matrix=N if nr<1e-12 else np.column_stack([N,y/nr]);
 try:
  a,_=nnls(matrix,x,maxiter=3*matrix.shape[1]+64);a=a[:len(b)];require(np.isfinite(a).all()and np.all(a>=0),'nonnegative finite dual');z=(R*float(np.linalg.norm(x-N@a))+float(b@a))/(R*R);require(np.isfinite(z)and z>=-1e-10,'finite dual bound');val=min(base,z+1e-10);return val,dict(active=len(b),status='dual')
 except (ValueError,RuntimeError,OverflowError):return base,dict(active=len(b),status='trivial_fallback')
