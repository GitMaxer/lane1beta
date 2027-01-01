"""A35 fixed FIT-only context chart and local factor updates.

No POS/class labels. Each source row supplies observed left/right context
counts. Unknown context columns are not invented. Bridge uses shared
unordered context counts. No global renormalization on local revisions.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from .geometry import immutable


def fixed_ppmi(x,marginal):
    if not sparse.issparse(x) or x.ndim!=2:raise ValueError("sparse observed context counts")
    p=np.asarray(marginal,dtype=float)
    if p.shape!=(x.shape[1],)or np.any(p<0)or not np.isfinite(p).all()or abs(p.sum()-1)>1e-8:raise ValueError("FIT marginal")
    z=x.tocoo(copy=True)
    if not np.isfinite(z.data).all()or np.any(z.data<0):raise ValueError("nonnegative observed counts")
    ok=p[z.col]>0
    z=sparse.coo_matrix((z.data[ok].astype(float),(z.row[ok],z.col[ok])),shape=x.shape)
    mass=np.asarray(z.tocsr().sum(1)).ravel()
    z.data=np.maximum(np.log(z.data/(np.maximum(mass[z.row],1e-30)*p[z.col])),0)
    z.eliminate_zeros();return z.tocsr(),mass

@dataclass(frozen=True,init=False,eq=False)
class ContextFactor:
    marginal:np.ndarray
    basis:np.ndarray
    def __init__(self,marginal,basis):
        p=np.asarray(marginal,dtype=float);b=np.asarray(basis,dtype=float)
        if p.ndim!=1 or b.ndim!=2 or b.shape[1]!=len(p) or not np.isfinite(b).all()or not np.isfinite(p).all()or np.any(p<0)or abs(p.sum()-1)>1e-8:raise ValueError("fixed factor")
        object.__setattr__(self,"marginal",immutable(p));object.__setattr__(self,"basis",immutable(b))

    @classmethod
    def fit(cls,X,width,seed):
        p=np.asarray(X.sum(0),dtype=float).ravel()
        if p.sum()<=0:raise ValueError("nonempty FIT")
        p/=p.sum();P,_=fixed_ppmi(X,p)
        svd=TruncatedSVD(n_components=width,n_iter=5,random_state=seed)
        svd.fit(P);return cls(p,svd.components_)

    def encode(self,X):
        p,m=fixed_ppmi(X,self.marginal);v=p@self.basis.T;n=np.linalg.norm(v,axis=1,keepdims=True)
        return v/np.maximum(n,1e-12),m,n[:,0]>1e-12

@dataclass(frozen=True,eq=False)
class FactorFrame:
    values:np.ndarray
    observed:tuple[np.ndarray,...]
    mass:tuple[np.ndarray,...]

@dataclass(frozen=True,eq=False)
class ContextChart:
    factors:tuple[ContextFactor,...]
    left_mask:np.ndarray
    collapse:sparse.csr_matrix

    @classmethod
    def fit(cls,X,features,vocab,widths=(24,24,16),seed=0):
        left=features//vocab<2
        C=sparse.coo_matrix((np.ones(len(features)),(np.arange(len(features)),features%vocab)),shape=(len(features),vocab)).tocsr()
        cols=np.flatnonzero(np.asarray(C.sum(0)).ravel());C=C[:,cols].tocsr()
        factors=tuple(ContextFactor.fit(M,w,seed+i)for i,(M,w)in enumerate(zip((X[:,left],X[:,~left],X@C),widths)))
        return cls(factors,np.frombuffer(left.tobytes(),dtype=bool),C)

    def encode(self,X):
        if not sparse.issparse(X)or X.shape[1]!=len(self.left_mask):raise ValueError("observed chart contexts")
        l=self.left_mask
        parts=[b.encode(M)for b,M in zip(self.factors,(X[:,l],X[:,~l],X@self.collapse))]
        return FactorFrame(immutable(np.concatenate([v/np.sqrt(3)for v,_,_ in parts],axis=1)),
                           tuple(present for _,_,present in parts),tuple(m for _,m,_ in parts))
