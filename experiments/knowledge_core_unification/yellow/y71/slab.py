"""All-rival rank-one bound, detached and training-only.
No inference intervention, target authority or state mutation here.
"""
import numpy as np
def margins(S,y):
    S=np.asarray(S,np.float64);y=np.asarray(y,dtype=int);r=S.copy();v=r[np.arange(len(y)),y].copy();r[np.arange(len(y)),y]=-np.inf
    return v-r.max(1)
def intervals(S,y,error,gain,floor=.05):
    S=np.asarray(S,np.float64);e=np.asarray(error,np.float64);y=np.asarray(y,dtype=int)
    if S.ndim!=2 or len(y)!=len(S) or e.shape!=(S.shape[1],) or not np.isfinite(S).all() or not np.isfinite(e).all() or not np.isfinite(gain) or gain<=0 or not 0<=floor<=1 or not np.all((0<=y)&(y<S.shape[1])):raise ValueError("finite actual score/error")
    m=margins(S,y);f=np.clip(m,0.,floor)
    lo=np.full(len(y),-np.inf);hi=np.full(len(y),np.inf)
    for i,t in enumerate(y):
        if m[i]<=0:continue
        c=gain*(e[t]-e);slack=f[i]-(S[i,t]-S[i]);pos=c>0;neg=c<0
        # The target has c=0. Other zero coefficient constraints already feasible.
        if pos.any():lo[i]=min(0.,float(np.max(slack[pos]/c[pos])))
        if neg.any():hi[i]=max(0.,float(np.min(slack[neg]/c[neg])))
    return lo,hi,m,f
def project(x,X,lo,hi,max_sweeps=128):
    x=np.asarray(x,np.float64);X=np.asarray(X,np.float64);lo=np.asarray(lo,np.float64);hi=np.asarray(hi,np.float64)
    if x.ndim!=1 or X.ndim!=2 or X.shape[1]!=len(x) or lo.shape!=(len(X),) or hi.shape!=(len(X),) or len(X)>128 or not np.isfinite(x).all() or not np.isfinite(X).all() or np.isnan(lo).any() or np.isnan(hi).any() or (lo>0).any() or (hi<0).any():raise ValueError("origin-feasible slabs")
    n=np.linalg.norm(X,axis=1);keep=(n>1e-14)&(np.isfinite(lo)|np.isfinite(hi));A=X[keep]/n[keep,None];l=lo[keep]/n[keep];h=hi[keep]/n[keep]
    def feasible(z,tol=1e-10):
        a=A@z;return bool(np.all(a>=l-tol)and np.all(a<=h+tol))
    a=A@x;viol=(a<l)|(a>h)
    alpha=1.
    neg=a<l;pos=a>h
    if neg.any():alpha=min(alpha,float(np.min(l[neg]/a[neg])))
    if pos.any():alpha=min(alpha,float(np.min(h[pos]/a[pos])))
    ray=x*max(0.,min(1.,alpha));z=x.copy()
    if not viol.any():return z,ray,dict(active=0,sweeps=0,fallback=False,ray_scale=1.)
    # Dykstra slab correction stored as one scalar per normalized row.
    p=np.zeros(len(A));converged=False
    for i in range(max_sweeps):
        old=z.copy()
        for j,q in enumerate(A):
            u=z+p[j]*q;s=float(q@u);v=float(np.clip(s,l[j],h[j]));z=u+(v-s)*q;p[j]=s-v
        if np.linalg.norm(z-old)<1e-10 and feasible(z):converged=True;break
    fallback=not converged or not feasible(z) or np.linalg.norm(z)>np.linalg.norm(x)+1e-9 or np.linalg.norm(z-x)>np.linalg.norm(ray-x)+1e-9
    if fallback:z=ray.copy()
    # Caller must independently check represented FP32 update. Not formal rounding proof.
    assert feasible(z,1e-8) and np.linalg.norm(z)<=np.linalg.norm(x)+1e-8
    return z,ray,dict(active=int(viol.sum()),sweeps=i+1,fallback=bool(fallback),ray_scale=float(alpha))
