"""Small observed Gaussian moments, exact 3D SPD distances and invariant views."""
from __future__ import annotations
import numpy as np
from .predictive_geometry_uncertainty import group_weights

LO=np.tril_indices(3)
SCALE=np.where(LO[0]==LO[1],1.,np.sqrt(2.))
RIDGES=(.002,.02,.2)
FLOOR=1e-4
G=9.80665


def pack(c):
    c=np.asarray(c,float)
    if c.shape[-2:]!=(3,3)or not np.isfinite(c).all()or not np.allclose(c,np.swapaxes(c,-1,-2),rtol=0,atol=1e-11):raise ValueError("symmetric finite covariance")
    return c[...,LO[0],LO[1]]*SCALE


def unpack(v):
    v=np.asarray(v,float)
    if v.shape[-1]!=6 or not np.isfinite(v).all():raise ValueError("six finite symmetric coefficients")
    c=np.zeros(v.shape[:-1]+(3,3))
    c[...,LO[0],LO[1]]=v/SCALE;c[...,LO[1],LO[0]]=v/SCALE
    return c


def moments(raw):
    a=np.asarray(raw,float)
    if a.ndim<2 or a.shape[-1]!=3 or a.shape[-2]<2 or not np.isfinite(a).all():raise ValueError("finite measured acceleration vectors")
    a=a/G;m=a.mean(-2);d=a-m[...,None,:];c=np.swapaxes(d,-1,-2)@d/a.shape[-2]+FLOOR*np.eye(3)
    return np.concatenate([m,pack(c)],axis=-1)


def decode(v):
    v=np.asarray(v,float)
    if v.shape[-1]!=9 or not np.isfinite(v).all():raise ValueError("nine moment coefficients")
    m=v[...,:3];c=unpack(v[...,3:]);val=np.linalg.eigvalsh(c)
    if np.any(val<=0):raise ValueError("SPD covariance required")
    return m,c


def matrix_function(c,kind):
    val,vec=np.linalg.eigh(c)
    if np.any(val<=0):raise ValueError("SPD eigenvalue")
    if kind=='root':f=np.sqrt(val)
    elif kind=='log':f=np.log(val)
    else:raise ValueError("matrix function")
    a=(vec*f[...,None,:])@np.swapaxes(vec,-1,-2)
    return (a+np.swapaxes(a,-1,-2))*.5


def flat(v,kind):
    m,c=decode(v)
    if kind=='raw':return np.asarray(v,float)
    if kind in ('root','log'):return np.concatenate([m,pack(matrix_function(c,kind))],axis=-1)
    val=np.linalg.eigvalsh(c);n=np.linalg.norm(m,axis=-1);eig=np.sqrt(val)
    if kind=='spectral':return np.concatenate([n[...,None],eig],axis=-1)
    if kind!='invariant':raise ValueError("flat geometry")
    u=np.divide(m,n[...,None],out=np.zeros_like(m),where=n[...,None]>1e-8)
    cu=np.einsum('...ij,...j->...i',c,u);vert=np.sum(u*cu,axis=-1)
    perp=np.maximum(np.trace(c,axis1=-2,axis2=-1)-vert,0)
    c2=np.sum(cu*cu,axis=-1);c3=np.einsum('...i,...ij,...j->...',cu,c,cu)
    cross=np.linalg.norm(cu-vert[...,None]*u,axis=-1)
    axis=np.stack([np.sqrt(np.maximum(vert,0)),np.sqrt(perp),np.maximum(c2,0)**.25,np.maximum(c3,0)**(1/6),np.sqrt(np.maximum(cross,0))],-1)
    axis=np.where((n>1e-8)[...,None],axis,0.)
    return np.concatenate([n[...,None],eig,axis],axis=-1)


def bures_components(m,c,root,i,j):
    """Mean/covariance squared distance terms, no learned target or frame."""
    dm=np.sum((m[i]-m[j])**2,axis=-1)
    a=root[i];mid=a@c[j]@a
    val=np.linalg.eigvalsh((mid+np.swapaxes(mid,-1,-2))*.5)
    if np.any(val< -1e-10):raise ValueError("unexpected negative SPD product eigenvalue")
    tr=np.trace(c[i],axis1=-2,axis2=-1)+np.trace(c[j],axis1=-2,axis2=-1)
    cv=tr-2*np.sqrt(np.maximum(val,0)).sum(-1)
    if np.any(cv < -1e-9*np.maximum(1.,tr)):raise ValueError("Bures negative distance beyond roundoff")
    return np.stack([dm,np.maximum(cv,0)],axis=-1)


def rotate(v,R):
    m,c=decode(v);R=np.asarray(R,float)
    if R.shape!=(3,3)or not np.isfinite(R).all()or not np.allclose(R.T@R,np.eye(3),atol=1e-12,rtol=0)or np.linalg.det(R)<=0:raise ValueError("proper 3D rotation")
    return np.concatenate([m@R.T,pack(R@c@R.T)],axis=-1)


def fit_weights(near,far,actors,ridge):
    """Positive FIT-only diagonal/block weights, fused with input scales."""
    from scipy.optimize import minimize
    n=np.asarray(near,float);f=np.asarray(far,float);g=np.asarray(actors)
    if n.ndim!=2 or n.shape!=f.shape or g.shape!=(len(n),)or not np.isfinite(n).all()or not np.isfinite(f).all()or np.any(n<0)or np.any(f<0):raise ValueError("paired finite distances")
    w=group_weights(g);s=np.maximum(.5*(w@(n+f)),1e-10)
    xn=n/s;xf=f/s;X=(xf-xn)/np.maximum((xf+xn).sum(1,keepdims=True),1e-12)
    d=X.shape[1];one=np.ones(d)
    if ridge is None:return one/s,dict(scales=s.tolist(),converged=True,objective=None,iterations=0)
    def loss(a):
        z=X@a
        obj=float(w@np.logaddexp(0,-z)+ridge*.5*np.mean((a-1)**2))
        derivative=-np.exp(-np.logaddexp(0,z))*w
        return obj,X.T@derivative+ridge*(a-1)/d
    res=minimize(loss,one,jac=True,method='L-BFGS-B',bounds=[(.01,128.)]*d,options={'ftol':1e-13,'gtol':1e-8,'maxiter':1000})
    a=res.x;return a/s,dict(scales=s.tolist(),weights_normalized=a.tolist(),converged=bool(res.success),objective=float(res.fun),iterations=int(res.nit))


def score(near,far,w):
    return (np.asarray(far)-np.asarray(near))@np.asarray(w)
