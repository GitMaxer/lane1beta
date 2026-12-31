"""M64 physically learned 64D input geometry.
Ridge cross-modal mapping learns only paired numeric cue/measured descriptor,
not action IDs. A bounded PSD metric is a 64x64 local transform. This is
detached research geometry, never a direct native Mesh/readout operation.
"""
import numpy as np
from .local_dendritic_intervention import unit
def fit(x,y,ridge):
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or x.shape[1]!=64 or y.ndim!=2 or len(x)!=len(y) or len(x)<8 or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(ridge) or ridge<=0:raise ValueError('finite paired physical FIT')
    center=x.mean(0);xc=x-center;yn=np.stack([unit(v) for v in y]);yc=yn-yn.mean(0)
    w=np.linalg.solve(xc.T@xc+ridge*np.eye(64),xc.T@yc);g=w@w.T;g=g/max(np.trace(g)/64,1e-12)
    eig,basis=np.linalg.eigh(g);eig=np.maximum(eig,0)
    return center,eig,basis

def transform(center,eig,basis,alpha):
    if not 0<=alpha<=1:raise ValueError('bounded metric mixture')
    scale=np.sqrt((1-alpha)+alpha*eig)
    return (basis*scale)@basis.T

def embed(points,center,matrix):
    x=np.asarray(points,float)
    if x.ndim!=2 or x.shape[1]!=64:raise ValueError('64D matrix input')
    return np.stack([unit(v) for v in (x-center)@matrix])
