"""Conservative dual lower bound for a spherical-cap relaxation.
Never treat nonexclusion or an outer-ball witness as an actual event.
A dual feasible value >1/2 rules out norm<=1 for these linear constraints.
"""
import numpy as np
from scipy.optimize import minimize

def dual_bound(A,b,tol=1e-7):
    A=np.asarray(A,float);b=np.asarray(b,float)
    if A.ndim!=2 or b.shape!=(A.shape[0],) or not np.isfinite(np.r_[A.ravel(),b]).all():raise ValueError('finite constraints')
    nr=np.linalg.norm(A,axis=1);zero=nr<1e-14
    if np.any(zero&(b>tol)):return dict(excluded=True,reason='zero-row',lower=None,outer_witness=False,violation=None)
    A=A[~zero]/nr[~zero,None];b=b[~zero]/nr[~zero]
    if not len(b):return dict(excluded=False,reason='empty constraints',lower=0.,outer_witness=True,violation=0.)
    def fun(l):
        x=A.T@l;return .5*float(x@x)-float(b@l),A@x-b
    # Bounding multipliers cannot create an invalid dual value; even a
    # premature stop yields a feasible nonnegative multiplier.
    r=minimize(fun,np.zeros(len(b)),jac=True,method='L-BFGS-B',bounds=[(0.,1000.)]*len(b),options={'maxiter':160,'ftol':1e-12,'gtol':1e-9})
    l=np.clip(np.asarray(r.x,float),0.,1000.);x=A.T@l;lower=float(b@l-.5*(x@x));viol=float(max(0.,np.max(b-A@x)))
    excluded=bool(np.isfinite(lower) and lower>.5+tol)
    witness=bool(not excluded and np.linalg.norm(x)<=1.+tol and viol<=tol)
    return dict(excluded=excluded,reason='dual lower bound' if excluded else 'outer relaxation unresolved' if not witness else 'outer witness only',lower=lower,outer_witness=witness,violation=viol)

def cap_constraints(base,coef,d,Q,lo,hi,radius=.55):
    base=np.asarray(base,float);d=np.asarray(d,float);Q=np.asarray(Q,float);lo=np.asarray(lo,float);hi=np.asarray(hi,float);n=len(base)
    if n<2 or d.shape!=base.shape or Q.shape[0]!=n or lo.shape!=base.shape or hi.shape!=base.shape or coef<=0:raise ValueError('cap ABI')
    X=np.column_stack([np.ones(n)/np.sqrt(n),Q,d]);U,s,_=np.linalg.svd(X,full_matrices=True);r=int((s>1e-10*max(1.,s[0])).sum());B=np.column_stack([d,U[:,r:]])
    amin=1./np.sqrt(1.+radius**2);e=np.zeros(B.shape[1]);e[0]=1.
    A=np.concatenate([B,-B,e[None,:]],axis=0);b=np.r_[(lo-base)/coef,(base-hi)/coef,amin]
    return A,b

def threshold_limits(inv,sign,tol=2e-4):
    sign=np.asarray(sign,float);n=len(sign);lo=np.zeros(n);hi=np.ones(n)*8.;f=inv['predict']
    f0=f(lo);f8=f(hi);target=-sign*tol;active=sign!=0
    impossible=active&np.where(sign>0,f8<target,f0>target)
    left=lo.copy();right=hi.copy()
    for _ in range(22):
        mid=.5*(left+right);v=f(mid);below=v<target;left=np.where(below,mid,left);right=np.where(below,right,mid)
    # Use outer bounds, not a numerically over-tight root.
    lo=np.where(sign>0,np.maximum(left-1e-5,0.),lo);hi=np.where(sign<0,np.minimum(right+1e-5,8.),hi)
    lo=np.where((sign>0)&(f0>=target),0.,lo);hi=np.where((sign<0)&(f8<=target),8.,hi)
    return lo,hi,impossible
