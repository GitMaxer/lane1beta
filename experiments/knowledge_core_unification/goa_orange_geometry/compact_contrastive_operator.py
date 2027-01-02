"""Research-only compact directed operator; finite observed inventory, no fact authority."""
import numpy as np
from scipy.optimize import minimize
from .local_contrastive_revision import D,global_features,probabilities

def quantize(t,bits):
    t=np.asarray(t,np.float64)
    if t.ndim!=1 or not np.isfinite(t).all() or bits not in (4,8):raise ValueError("finite coefficients and bits")
    lim=2**(bits-1)-1
    scale=max(np.max(abs(t))/lim,np.finfo(float).tiny)
    q=np.clip(np.rint(t/scale),-lim,lim).astype(np.int8)
    if bits==8:return q.view(np.uint8),scale,len(t)
    a=(q.astype(np.int16)+8).astype(np.uint8)
    if len(a)%2:a=np.r_[a,np.uint8(8)]
    return (a[::2]|(a[1::2]<<4)),scale,len(t)

def decode(p,bits):
    a,s,n=p
    if bits==4:
        b=np.empty(len(a)*2,np.int8);b[::2]=(a&15).astype(np.int8)-8;b[1::2]=(a>>4).astype(np.int8)-8
    elif bits==8:b=a.view(np.int8)
    else:raise ValueError("bits")
    return b[:n].astype(float)*s

def compress(t,bits):
    # Independent W/p scales; a conservative scalar coefficient error radius per block.
    blocks=[quantize(t[:-D],bits),quantize(t[-D:],bits)]
    approx=np.concatenate([decode(b,bits)for b in blocks])
    error=[np.nextafter(np.max(abs(t[:-D]-approx[:-D])),np.inf),np.nextafter(np.max(abs(t[-D:]-approx[-D:])),np.inf)]
    return blocks,approx,np.array(error),sum(b[0].nbytes+8 for b in blocks)+16

def fast_score(inv,t):
    return (-2*np.einsum('nd,nkd->nk',inv.x@t[:-D].reshape(D,D),inv.y)+inv.y**2@t[-D:])/D

def certified(inv,t,radius,max_ref):
    """Bound scores relative to canonical global_features @ exact float64 t.
    Inputs limited to safe range to avoid overflow/subnormal regime. The explicit
    2^-40 margin dominates the usual binary64 reduction/multiply forward error
    with <=156 terms. Strict intervals; ties always defer.
    """
    t=np.asarray(t,np.float64);radius=np.asarray(radius,np.float64)
    if t.shape!=(D*D+D,) or radius.shape!=(2,):raise ValueError("compatible directed coefficients/radii")
    if np.max(abs(inv.x))>1e6 or np.max(abs(inv.y))>1e6 or np.max(abs(t))>1e6 or np.max(radius)>1e6 or max_ref>1e6:raise ValueError("unqualified numerical range")
    if max_ref<0 or np.any(radius<0) or not np.isfinite(np.r_[t,radius,max_ref]).all():raise ValueError("finite calibrated radius")
    s=fast_score(inv,t)
    a=2*np.sum(abs(inv.x),axis=1)[:,None]*np.sum(abs(inv.y),axis=2)/D
    b=np.sum(inv.y**2,axis=2)/D
    e=(a*radius[0]+b*radius[1])+(a+b)*max(1.,np.max(abs(t)),max_ref)*2**-40+2**-100
    e=np.nextafter(e,np.inf)
    lo=np.nextafter(s-e,-np.inf);hi=np.nextafter(s+e,np.inf)
    win=np.argmin(np.where(inv.mask,s,np.inf),axis=1)
    others=inv.mask.copy();others[np.arange(len(win)),win]=False
    ok=hi[np.arange(len(win)),win]<np.min(np.where(others,lo,np.inf),axis=1)
    return s,lo,hi,win,ok

def truncate(t,r):
    u,s,v=np.linalg.svd(t[:-D].reshape(D,D),full_matrices=False)
    return np.r_[(u[:,:r]*np.sqrt(s[:r])).ravel(),(v[:r].T*np.sqrt(s[:r])).ravel(),t[-D:]]

def expand(t,r):
    u=t[:D*r].reshape(D,r);v=t[D*r:2*D*r].reshape(D,r)
    return np.r_[(u@v.T).ravel(),t[-D:]]

def rank_score(inv,t,r):
    u=t[:D*r].reshape(D,r);v=t[D*r:2*D*r].reshape(D,r)
    return (-2*np.einsum('nr,nkr->nk',inv.x@u,inv.y@v)+inv.y**2@t[-D:])/D

def fit_rank(inv,initial,w,r,reg):
    F=global_features(inv,'cross_full');center=np.r_[np.eye(D).ravel(),np.ones(D)]
    def f(t):
        theta=expand(t,r);s=F@theta;p,z=probabilities(s,inv.mask);e=-p;e[np.arange(len(inv.t)),inv.t]+=1;e*=w[:,None]
        delta=theta-center
        g=np.einsum('nk,nkd->d',e,F)+2*reg*delta/len(theta)
        G=g[:-D].reshape(D,D);u=t[:D*r].reshape(D,r);v=t[D*r:2*D*r].reshape(D,r)
        return float(w@(s[np.arange(len(inv.t)),inv.t]+z)+reg*np.mean(delta**2)),np.r_[(G@v).ravel(),(G.T@u).ravel(),g[-D:]]
    q=minimize(f,initial,jac=True,method='L-BFGS-B',bounds=[(-8.,8.)]*(2*D*r)+[(0.,8.)]*D,options={'maxiter':512,'ftol':1e-10,'gtol':1e-7})
    return q.x,dict(converged=bool(q.success),iterations=int(q.nit),loss=float(q.fun))
