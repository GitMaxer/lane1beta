"""Orthogonal chart interpolation with explicit principal-alignment refusal."""
from __future__ import annotations
import numpy as np
def validate(a,b,w):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.ndim!=2 or a.shape!=b.shape or not 1<=a.shape[1]<=a.shape[0] or not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(w) or not 0<=w<=1:raise ValueError('incompatible chart or gain')
    for u in (a,b):
        if not np.allclose(u.T@u,np.eye(u.shape[1]),atol=1e-10,rtol=0.):raise ValueError('nonorthogonal chart')
    return a,b

def angles(a,b):
    return np.arccos(np.clip(np.linalg.svd(a.T@b,compute_uv=False),0,1))

def geodesic(a,b,w):
    a,b=validate(a,b,w)
    if w==0:return a.copy()
    if w==1:return b.copy()
    L,s,Rt=np.linalg.svd(a.T@b,full_matrices=False)
    if s[-1]<1e-10:raise ValueError('ambiguous principal alignment')
    A=a@L;B=b@Rt.T;s=np.clip(s,0,1);theta=np.arccos(s);sin=np.sin(theta)
    # Near coincident directions use continuous spherical interpolation weights.
    t=np.ones_like(theta)*(1-w);v=np.ones_like(theta)*w
    k=sin>1e-7;t[k]=np.sin((1-w)*theta[k])/sin[k];v[k]=np.sin(w*theta[k])/sin[k]
    Q=A*t+B*v;Q,_=np.linalg.qr(Q,mode='reduced')
    if not np.allclose(Q.T@Q,np.eye(Q.shape[1]),atol=1e-11,rtol=0.):raise ValueError('chart interpolation')
    return Q

def chordal(a,b,w):
    a,b=validate(a,b,w);_,V=np.linalg.eigh((1-w)*(a@a.T)+w*(b@b.T));k=a.shape[1]
    if k==len(V):return V
    vals=np.linalg.eigvalsh((1-w)*(a@a.T)+w*(b@b.T))
    if vals[-k]-vals[-k-1]<1e-10:raise ValueError('ambiguous projector cutoff')
    return V[:,-k:]
