"""Minimum symmetric-error affine orthogonal involution (detached candidate).

For x=m+d/2, y=m-d/2, R(z)=c+(I-2P)(z-c), where P is an
orthogonal projector, the directional mean squared error is
||(I-P)d||^2 + 4||P(m-c)||^2. Maximize trace(P C) for
C=mean(dd^T - 4(m-c)(m-c)^T). Positive eigenvectors minimize the
symmetric objective at a bounded rank. No target, role name or output
vector is read during inference.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Involution:
    center: bytes
    axes: bytes
    width: int
    rank: int

    def apply(self,x):
        z=np.asarray(x,float)
        if z.ndim<1 or z.shape[-1]!=self.width or not np.isfinite(z).all():
            raise ValueError("finite input of qualified width required")
        c=np.frombuffer(self.center,"<f8")
        u=np.frombuffer(self.axes,"<f8").reshape(self.width,self.rank)
        return z-2*((z-c)@u)@u.T


def fit(a,b,rank):
    a,b=np.asarray(a,float),np.asarray(b,float)
    if (a.ndim!=2 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all()
        or not np.isfinite(b).all() or type(rank) is not int or rank<0):
        raise ValueError("paired finite matrix and nonnegative rank required")
    m=(a+b)/2
    c=np.mean(m,axis=0)
    d=a-b
    v=m-c
    C=(d.T@d-4*v.T@v)/len(a)
    e,u=np.linalg.eigh(C)
    cut=min(rank,int(np.sum(e>1e-12)))
    axes=u[:,-cut:] if cut else np.empty((a.shape[1],0))
    return Involution(c.astype("<f8").tobytes(),axes.astype("<f8").tobytes(),a.shape[1],cut)
