"""Vectorized contextual read arithmetic; current source qualification external."""
import numpy as np
def permutation(T):
    d=np.asarray(T['dest']);p=np.asarray(T['triangle'])
    if d.shape!=(8,) or p.shape!=(8,3) or sorted(d.tolist())!=list(range(8)) or any(sorted(r.tolist())!=[0,1,2] for r in p):raise ValueError('bijective transform')
    out=np.empty(32,dtype=np.intp)
    for i,j in enumerate(d):
        out[4*j]=4*i
        for k,v in enumerate(p[i]):out[4*j+1+v]=4*i+1+k
    return out
def projection(z):
    a=np.asarray(z,dtype=float)
    if a.ndim!=2 or a.shape[1]!=32 or not np.isfinite(a).all():raise ValueError('batch field')
    v=a.reshape(-1,4);mass=v[:,0];b=v[:,1:];s=np.sort(b,axis=1)[:,::-1];prefix=np.cumsum(s,axis=1);k=np.arange(1,4)
    t=(prefix-mass[:,None])/(k+1);valid=(s>t)&(np.column_stack((s[:,1:],np.full(len(s),-np.inf)))<=t)
    theta=np.where(valid,t,0.).sum(axis=1);none=~valid.any(axis=1)
    p=np.maximum(b-theta[:,None],0.);p[none]=0.
    heavy=p.sum(axis=1)>1
    if np.any(heavy):
        sh=s[heavy];th=(prefix[heavy]-1.)/k;good=(sh>th)&(np.column_stack((sh[:,1:],np.full(len(sh),-np.inf)))<=th);assert np.all(good.sum(axis=1)==1)
        p[heavy]=np.maximum(b[heavy]-np.where(good,th,0.).sum(axis=1)[:,None],0.)
    out=np.column_stack((p.sum(axis=1),p));return out.reshape(a.shape)
def read(X,D,M,Q,T):
    x=np.asarray(X,dtype=float);d=np.asarray(D,dtype=float);m=np.asarray(M,dtype=float);q=np.asarray(Q,dtype=float)
    if x.ndim!=2 or x.shape[1]!=256 or d.shape!=(256,) or m.shape!=(256,32) or q.ndim!=2 or q.shape[0]!=256 or not all(np.isfinite(v).all() for v in (x,d,m,q)) or np.any(abs(np.linalg.norm(x,axis=1)-1)>1e-10):raise ValueError('actual feature geometry')
    gather=permutation(T);u=x+d;n=np.linalg.norm(u,axis=1);valid=n>1e-12
    u=np.divide(u,n[:,None],out=np.zeros_like(u),where=valid[:,None]);rho=np.linalg.norm(u@q,axis=1);valid&=rho>=.25
    out=np.zeros((len(x),32),dtype=float)
    if np.any(valid):
        z=(u[valid]@m)/np.maximum(.5,rho[valid,None]);out[valid]=projection(z[:,gather])
    return out,valid,rho
