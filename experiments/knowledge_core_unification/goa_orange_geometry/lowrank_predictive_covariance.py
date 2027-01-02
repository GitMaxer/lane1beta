"""Positive diagonal+low-rank uncertainty geometry with compact exact scoring."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .predictive_geometry_uncertainty import group_weights


@dataclass(frozen=True)
class LowRankCovariance:
    diagonal:np.ndarray
    factors:np.ndarray

    def __post_init__(self):
        d=np.array(self.diagonal,float,copy=True);u=np.array(self.factors,float,copy=True)
        if d.ndim!=1 or not len(d) or u.ndim!=2 or len(u)!=len(d) or not 1<=u.shape[1]<len(d):raise ValueError("compact covariance shape")
        if not np.isfinite(d).all() or not np.isfinite(u).all() or np.any(d<=0):raise ValueError("positive finite covariance")
        d.flags.writeable=False;u.flags.writeable=False
        object.__setattr__(self,"diagonal",d);object.__setattr__(self,"factors",u)

    @property
    def nbytes(self):return self.diagonal.nbytes+self.factors.nbytes

    @property
    def dense(self):return np.diag(self.diagonal)+self.factors@self.factors.T

    @property
    def ndim(self):return len(self.diagonal)

    def prepare(self):return PreparedLowRank.from_shape(self)

    def score(self,residual):return self.prepare().scores(residual)

    def region(self,n,radius):return self.prepare().region(n,radius)


@dataclass(frozen=True)
class PreparedLowRank:
    invsqrt:np.ndarray
    V:np.ndarray
    gram_chol:np.ndarray
    diag:np.ndarray
    logdet:float

    @classmethod
    def from_shape(cls,shape):
        s=1/np.sqrt(shape.diagonal);v=s[:,None]*shape.factors
        if not np.isfinite(v).all():raise ValueError("finite whitened factors")
        chol=np.linalg.cholesky(np.eye(v.shape[1])+v.T@v)
        logdet=float(np.sum(np.log(shape.diagonal))+2*np.sum(np.log(np.diag(chol))))
        diag=shape.diagonal+np.sum(shape.factors**2,axis=1)
        if not np.isfinite(diag).all() or not np.isfinite(logdet):raise ValueError("finite covariance geometry")
        for a in (s,v,chol,diag):a.flags.writeable=False
        return cls(s,v,chol,diag,logdet)

    @property
    def nbytes(self):return sum(a.nbytes for a in (self.invsqrt,self.V,self.gram_chol,self.diag))+8

    def scores(self,residual):
        r=np.asarray(residual,float)
        if r.ndim!=2 or r.shape[1]!=len(self.invsqrt) or not np.isfinite(r).all():raise ValueError("finite typed residual width")
        z=r*self.invsqrt
        m=np.linalg.solve(self.gram_chol.T,np.linalg.solve(self.gram_chol,self.V.T@z.T)).T
        err=z-m@self.V.T
        # exact variational identity, avoids catastrophic Woodbury subtraction.
        out=np.sqrt(np.sum(err**2,1)+np.sum(m**2,1))
        if not np.isfinite(out).all():raise ValueError("score overflow")
        return out

    def region(self,n,radius):
        if not isinstance(n,(int,np.integer)) or n<0 or not np.isfinite(radius) or radius<=0:raise ValueError("finite positive region")
        d=len(self.diag);half=radius*np.sqrt(self.diag)
        logvolume=.5*d*math.log(math.pi)-math.lgamma(.5*d+1)+d*math.log(radius)+self.logdet/2
        if not np.isfinite(half).all() or not np.isfinite(logvolume):raise ValueError("region overflow")
        return np.broadcast_to(half,(n,d)),float(logvolume)


def residual_covariance(residual,groups):
    r=np.asarray(residual,float);g=np.asarray(groups)
    if r.ndim!=2 or len(r)!=len(g) or not np.isfinite(r).all():raise ValueError("FIT residual rows")
    m=(r*group_weights(g)[:,None]).T@r
    v=max(float(np.trace(m)/len(m)),1e-6)
    return .9*(m+m.T)*.5+(.1*v+1e-6)*np.eye(len(m))


def gaussian_objective(c,model):
    # Fit objective, dense dxd temporary not part of retained/query state.
    m=model.dense;chol=np.linalg.cholesky(m)
    return float(np.sum(np.log(np.diag(chol)))+.5*np.trace(np.linalg.solve(chol.T,np.linalg.solve(chol,c))))


def spectral_init(c,rank,floor=None):
    c=np.asarray(c,float)
    if c.ndim!=2 or c.shape[0]!=c.shape[1] or not np.isfinite(c).all() or not np.allclose(c,c.T):raise ValueError("symmetric finite FIT covariance")
    d=len(c)
    if not isinstance(rank,(int,np.integer)) or not 1<=rank<d:raise ValueError("factor rank")
    val,vec=np.linalg.eigh(c)
    if val[0]<=0:raise ValueError("positive FIT covariance required")
    f=max(1e-6,1e-5*float(np.trace(c)/d)) if floor is None else float(floor)
    if not np.isfinite(f) or f<=0:raise ValueError("positive floor")
    baseline=max(float(np.mean(val[:-rank])),f)
    U=vec[:,-rank:]*np.sqrt(np.maximum(val[-rank:]-baseline,0))
    D=np.maximum(np.diag(c)-np.sum(U*U,axis=1),f)
    return LowRankCovariance(D,U)


def factor_em(c,rank,max_iter=2000,tol=1e-10):
    c=np.asarray(c,float)
    if max_iter<1 or not 0<tol<1:raise ValueError("optimization limits")
    model=spectral_init(c,rank)
    floor=max(1e-6,1e-5*float(np.trace(c)/len(c)))
    before=gaussian_objective(c,model);initial=before
    min_improvement=math.inf;converged=False;stop='iteration_limit'
    for i in range(1,max_iter+1):
        D,U=model.diagonal,model.factors
        T=U/D[:,None]
        B=np.linalg.solve(np.eye(rank)+U.T@T,np.eye(rank))
        Cxz=c@T@B
        Ezz=B+B@T.T@c@T@B
        newU=np.linalg.solve(Ezz,Cxz.T).T
        newD=np.maximum(np.diag(c)-np.sum(newU*Cxz,axis=1),floor)
        candidate=LowRankCovariance(newD,newU)
        obj=gaussian_objective(c,candidate)
        improvement=before-obj
        if not np.isfinite(obj) or improvement < -1e-10*max(1.,abs(before)):
            stop='monotone_refusal';break
        if improvement<0: # a tiny rounded increase is not committed.
            converged=True;stop='rounded_stationary';break
        min_improvement=min(min_improvement,improvement)
        model=candidate;before=obj
        if improvement<tol*max(1.,abs(obj)):
            converged=True;stop='objective_tolerance';break
    return model,dict(initial_objective=initial,objective=before,iterations=i,converged=converged,stop=stop,
                      min_accepted_improvement=0. if not np.isfinite(min_improvement) else min_improvement,
                      minimum_diagonal=float(np.min(model.diagonal)),floor=floor)
