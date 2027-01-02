"""Batched FIT-only ridge hyperparameter selection with exact final fit.

The regularization fraction is scaled by the centered covariance of each
leave-one-out fit split (not global FIT or held data). Vectorize the independent
positive ridge solves; keep the singular zero-regularization least-squares
path unchanged. Ambiguous score ties/nonfinite/oversized workspace fall back
to the scalar reference. No calibration or held observations enter selection.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

CHOICES=(0.,.001,.01,.05,.1,.25,.5,1.)


def ridge_fit(X,Y,fraction):
    xc,yc=X.mean(0),Y.mean(0)
    a,b=X-xc,Y-yc
    d=X.shape[1]
    scale=float(np.trace(a.T@a)/d)
    if fraction:
        W=np.linalg.solve(a.T@a + fraction*scale*np.eye(d), a.T@b)
    else:
        W=np.linalg.lstsq(a,b,rcond=None)[0]
    return np.vstack((W,yc-xc@W))


def scalar_select(X,Y):
    scores=[]
    for f in CHOICES:
        errors=[]
        for i in range(len(X)):
            keep=np.arange(len(X))!=i
            M=ridge_fit(X[keep],Y[keep],f)
            errors.append(np.sum((np.r_[X[i],1.]@M-Y[i])**2))
        scores.append(float(np.mean(errors)))
    f=CHOICES[int(np.argmin(scores))]
    return ridge_fit(X,Y,f),f,tuple(scores)


@dataclass(frozen=True)
class RidgeSelection:
    matrix: np.ndarray
    fraction: float
    scores: tuple[float,...]
    fallback: bool
    logical_workspace_bytes: int


def select_batched(X,Y,*,max_workspace_bytes=8<<20):
    X,Y=np.asarray(X,dtype=np.float64),np.asarray(Y,dtype=np.float64)
    if (X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or len(X)<3
        or not np.isfinite(X).all() or not np.isfinite(Y).all()
        or type(max_workspace_bytes)is not int or max_workspace_bytes<0):
        raise ValueError("finite paired FIT rows and workspace budget")
    n,d=X.shape;q=Y.shape[1];k=len(CHOICES)-1
    if not d or not q:
        raise ValueError("nonzero dimensions")
    # Conservative logical array estimate; includes both gathered/centered
    # fold data and stacked systems/solutions, not Python/BLAS RSS.
    workspace=(2*n*(n-1)*(d+q)+n*(d+q)+n*d*d+n*d*q+
               k*n*(d*d+2*d*q+2*q))*8+n*n
    def fallback():
        M,f,s=scalar_select(X,Y)
        return RidgeSelection(M,f,s,True,0)
    if workspace>max_workspace_bytes or n>128 or d>32 or q>32:
        return fallback()
    try:
        # Keep each fold's exact local scale, independently re-computed.
        mask=~np.eye(n,dtype=bool)
        fx=np.broadcast_to(X,(n,n,d))[mask].reshape(n,n-1,d)
        fy=np.broadcast_to(Y,(n,n,q))[mask].reshape(n,n-1,q)
        xm,ym=fx.mean(axis=1),fy.mean(axis=1)
        ax,ay=fx-xm[:,None,:],fy-ym[:,None,:]
        gram=ax.transpose(0,2,1)@ax
        cov=ax.transpose(0,2,1)@ay
        scale=np.trace(gram,axis1=1,axis2=2)/d
        if not np.all(scale>1e-14):
            return fallback()
        systems=gram[None]+(np.asarray(CHOICES[1:])[:,None,None,None]*
            scale[None,:,None,None]*np.eye(d)[None,None])
        rhs=np.broadcast_to(cov,(k,n,d,q))
        weights=np.linalg.solve(systems,rhs)
        pred=np.einsum("ni,kniq->knq",X-xm,weights)+ym[None,:,:]
        positive=np.mean(np.sum((pred-Y[None])**2,axis=2),axis=1)
        # Exact scalar reference for lambda zero; near-singular input need
        # not rely on normal equations or an altered pseudoinverse cutoff.
        zero=[]
        for i in range(n):
            m=ridge_fit(fx[i],fy[i],0.)
            zero.append(np.sum((np.r_[X[i],1.]@m-Y[i])**2))
        scores=np.r_[np.mean(zero),positive]
        if not np.isfinite(scores).all():
            return fallback()
        ranked=np.sort(scores)
        # Do not let a floating-point summation tie decide the chosen
        # scientific regularization fraction differently than reference.
        guard=128*np.finfo(np.float64).eps*max(1.,float(ranked[-1]))
        if ranked[1]-ranked[0]<=guard:
            return fallback()
        fraction=CHOICES[int(np.argmin(scores))]
        # Final numerical matrix uses exactly the original scalar fit.
        return RidgeSelection(ridge_fit(X,Y,fraction),fraction,
                              tuple(map(float,scores)),False,workspace)
    except np.linalg.LinAlgError:
        return fallback()
