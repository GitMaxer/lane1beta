"""Small-span primal/dual bounds for Pareto source slabs; detached."""
import numpy as np
from scipy.optimize import minimize
def req(v,m):
 if not v:raise ValueError(m)
def solve(x,Q,lo,hi,incumbent):
 x=np.asarray(x,np.float64);Q=np.asarray(Q,np.float64);lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64);z0=np.asarray(incumbent,np.float64)
 req(x.ndim==1 and Q.ndim==2 and Q.shape[1]==len(x)and lo.shape==hi.shape==(len(Q),)and z0.shape==x.shape and np.isfinite(x).all()and np.isfinite(Q).all()and np.isfinite(z0).all()and not np.isnan(lo).any()and not np.isnan(hi).any(),"bounded finite source slab")
 R=float(np.linalg.norm(x));req(R>0 and np.linalg.norm(z0)<=R+1e-6,"bounded incumbent")
 maskhi=np.isfinite(hi);masklo=np.isfinite(lo);A=np.vstack((Q[maskhi],-Q[masklo]));b=np.concatenate((hi[maskhi],-lo[masklo]))
 n=np.linalg.norm(A,axis=1);keep=n>1e-14;req(np.all(b[~keep]>=-1e-8),"zero source row feasible")
 A=A[keep]/n[keep,None];b=b[keep]/n[keep]
 # Retain row span and teacher x; no arbitrary outside-span rotations.
 # The incumbent can have rounding residual; project only for start.
 _,s,Vh=np.linalg.svd(np.vstack((A,x[None,:]/R)),full_matrices=False)
 U=Vh[s>1e-11].T;C=A@U;c=U.T@x;k=U.shape[1]
 # Explicit residual check: omitted numerical span cannot lose an active row.
 if A.size:req(np.max(np.abs(A-C@U.T))<1e-9,"complete constraint span")
 req(np.linalg.norm(x-U@c)<1e-9,"complete teacher span")
 zstart=U.T@z0
 def fun(w):return -float(c@w)
 def grad(w):return -c
 cons=[dict(type="ineq",fun=lambda w:R*R-float(w@w),jac=lambda w:-2*w)]
 if len(b):cons.append(dict(type="ineq",fun=lambda w:b-C@w,jac=lambda w:-C))
 p=minimize(fun,zstart,jac=grad,method="SLSQP",constraints=cons,options=dict(ftol=1e-11,maxiter=300))
 q=U@p.x;valid=bool(np.all(A@q<=b+1e-8)and np.linalg.norm(q)<=R+1e-8)
 # A valid upper bound is obtained even without dual optimizer convergence.
 # Optimize in reduced space for speed, then evaluate unsmoothed bound
 # in original coordinates at nonnegative dual vector.
 eps=1e-12
 def df(lam):
  v=c-C.T@lam;nn=float(np.sqrt(v@v+eps*eps));return float(b@lam+R*nn),b-R*(C@v)/nn
 if len(b):
  d=minimize(df,np.zeros(len(b)),jac=True,method="L-BFGS-B",bounds=[(0.,None)]*len(b),options=dict(ftol=1e-13,gtol=1e-9,maxiter=500))
  lam=np.maximum(d.x,0.);upper=float(b@lam+R*np.linalg.norm(x-A.T@lam));upper=min(upper,R*R)
 else:upper=R*R
 req(np.isfinite(upper),"finite dual bound")
 return q,dict(rank=k,primal_success=bool(p.success),primal_valid=valid,primal_dot=float(x@q),dual_upper=upper,incumbent_dot=float(x@z0),radius=R,execution_permitted=False)
