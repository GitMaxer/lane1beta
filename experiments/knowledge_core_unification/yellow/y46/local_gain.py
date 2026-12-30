"""One-dimensional convex native local-credit utility solver (detached)."""
import numpy as np
from selection import margins,require
def objective(alpha,S,y,D,current_score,current_target,current_delta,lam=4.,floor=.05):
    m0=margins(S,y);m=margins(S+alpha*D,y)
    # Mean frozen source loss plus actual current teacher loss, not an external W fit.
    current=current_score+alpha*current_delta
    cur=current[current_target]-max(current[i]for i in range(len(current))if i!=current_target)
    reserve=np.clip(m0,0.,floor)
    return float(np.mean(np.logaddexp(0.,-m))+np.logaddexp(0.,-cur)+lam*np.mean(np.where(m0>0,np.maximum(reserve-m,0.),0.)))
def solve(S,y,D,current_score,current_target,current_delta,lam=4.,floor=.05):
    S=np.asarray(S,np.float64);y=np.asarray(y,dtype=int);D=np.asarray(D,np.float64);s=np.asarray(current_score,np.float64);d=np.asarray(current_delta,np.float64)
    require(S.ndim==2 and D.shape==S.shape and len(y)==len(S)>0 and 1<S.shape[1]<=128 and len(S)<=512 and s.shape==d.shape==(S.shape[1],) and 0<=current_target<len(s)and np.all((0<=y)&(y<len(s))) and all(np.isfinite(v).all()for v in (S,D,s,d))and np.isfinite(lam)and lam>=0 and np.isfinite(floor)and floor>=0,"bounded finite local score geometry")
    f=lambda a:objective(a,S,y,D,s,current_target,d,lam,floor)
    lo,hi=0.,1.
    # Convex objective: each margin is a min of affine lines, softplus with
    # nonpositive input derivative yields convex loss; floor hinge convex.
    for _ in range(64):
        if hi-lo<1e-12:break
        x=(2*lo+hi)/3.;z=(lo+2*hi)/3.
        if f(x)<f(z):hi=z
        else:lo=x
    values=[(f(a),a)for a in (0.,.5,1.,lo,(lo+hi)/2,hi)]
    best=min(v for v,a in values);a=max(a for v,a in values if v<=best+1e-12)
    return dict(alpha=a,objective=f(a),zero=f(0.),half=f(.5),stock=f(1.),execution_permitted=False)
