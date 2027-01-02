"""Diagnostic *necessary* reachable-envelope, not a training oracle.
Coordinate extrema over norm-bounded orthogonal residual are analytic.
Global [0,8] constraints only shrink this envelope. Native nonlinear
predictor monotonic only certified where initial/forcing voltages <= E_exc.
Observed noise offsets are applied retrospectively, never to the action.
"""
import numpy as np

def envelope(g,u,rho,d,Q,angle,radius):
    g=np.asarray(g,float);u=np.asarray(u,float);d=np.asarray(d,float);Q=np.asarray(Q,float)
    if g.ndim!=1 or d.shape!=g.shape or u.shape!=g.shape or Q.shape[0]!=len(g) or not np.isfinite(np.r_[g,u,d,Q.ravel(),rho,angle,radius]).all() or radius<0:raise ValueError('chart')
    if angle==0:return g.copy(),g.copy()
    # Orthogonal chart includes centered base, d and role/context vectors.
    # Include constant explicitly for the zero-sum subspace.
    X=np.column_stack([np.ones(len(g))/np.sqrt(len(g)),Q,d])
    U,s,_=np.linalg.svd(X,full_matrices=False);U=U[:,s>1e-10*max(1.,s[0])]
    p=np.sqrt(np.clip(1.-np.sum(U*U,axis=1),0.,1.))
    h=[]
    for sign in (-1.,1.):
        a=sign*p
        # Derivative (a-d*t)/(1+t^2)^1.5; endpoints and stationary.
        t=np.divide(a,d,out=np.zeros_like(d),where=abs(d)>1e-30)
        t=np.clip(t,0.,radius)
        h.append(np.stack([d,(d+a*radius)/np.sqrt(1.+radius**2),(d+a*t)/np.sqrt(1.+t*t)]))
    const=g.mean()+rho*np.cos(angle)*u
    lo=const+rho*np.sin(angle)*np.min(h[0],axis=0)
    hi=const+rho*np.sin(angle)*np.max(h[1],axis=0)
    return np.maximum(lo,0.),np.minimum(hi,8.)

def counts(m,lo,hi,o,cert,sp,tol=2e-4):
    m,lo,hi=np.asarray(m),np.asarray(lo),np.asarray(hi);o=np.asarray(o,bool);cert=np.asarray(cert,bool);sp=np.asarray(sp,bool)
    valid=o&cert&((m>=0)==sp)
    reachable=valid&(lo<=tol)&(hi>=-tol)
    return dict(cells=len(m),open=int(o.sum()),monotonic_open=int((o&cert).sum()),valid=int(valid.sum()),possible=int(reachable.sum()),rise=int((reachable&~sp).sum()),fall=int((reachable&sp).sum()),unresolved=int((o&~cert).sum()),both=int(np.any(reachable&sp) and np.any(reachable&~sp)))

def add(a,b):
    for k,v in b.items():a[k]=a.get(k,0)+int(v)
