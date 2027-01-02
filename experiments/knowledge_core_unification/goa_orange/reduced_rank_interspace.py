"""Explicit low-rank candidate overlap, with unobserved target complement.

A source chart may not have a full-rank correspondence to a target chart.
Fit rank-limited ridge or partial isometry on paired observations. Store
factors P,Q and affine origin; target residual outside row-space(Q) is NOT
a reconstructed observation. Any mean-filled full vector is candidate-only.
No HKB authority, native integration or graph search.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
import json

import numpy as np


FRACTIONS=(0.,.001,.01,.05,.1,.25,.5,1.)


def _group_weights(groups):
    _,idx,count=np.unique(groups,return_inverse=True,return_counts=True)
    w=1./count[idx]
    return w/w.sum()


def _arrays(X,Y,groups):
    x,y=np.asarray(X,dtype=np.float64),np.asarray(Y,dtype=np.float64)
    g=np.asarray(groups)
    if (x.ndim!=2 or y.ndim!=2 or len(x)!=len(y) or g.shape!=(len(x),)
            or not 1<=x.shape[1]<=128 or not 1<=y.shape[1]<=128
            or not 3<=len(x)<=4096 or not 2<=len(set(g))<=128
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("bounded finite paired grouped observations")
    return x,y,g


def _frozen(a):
    a=np.ascontiguousarray(a,dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape)


@dataclass(frozen=True)
class OverlapProjection:
    coordinates:tuple[float,...]
    approximate_full:tuple[float,...]
    unknown_target_rank:int
    map_digest:str
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True,eq=False)
class RankMap:
    P:np.ndarray
    Q:np.ndarray
    origin:np.ndarray
    kind:str
    requested_rank:int
    fraction:float
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        p,q,t=(_frozen(a)for a in (self.P,self.Q,self.origin))
        if (p.ndim!=2 or q.ndim!=2 or t.shape!=(q.shape[1],)
            or p.shape[1]!=q.shape[0] or not min(p.shape[0],q.shape[1])>=p.shape[1]
            or not all(np.isfinite(a).all()for a in (p,q,t))
            or self.kind not in ("ridge","isometry")
            or type(self.requested_rank)is not int or not p.shape[1]<=self.requested_rank
            or not np.isfinite(self.fraction)or self.fraction<0):
            raise ValueError("finite compatible rank map")
        if not np.allclose(q@q.T,np.eye(len(q)),rtol=0,atol=2e-10):
            raise ValueError("orthonormal target overlap")
        if self.kind=="isometry"and not np.allclose(p.T@p,np.eye(len(q)),rtol=0,atol=2e-10):
            raise ValueError("isometric source overlap")
        object.__setattr__(self,"P",p);object.__setattr__(self,"Q",q);object.__setattr__(self,"origin",t)

    @property
    def effective_rank(self):
        return self.P.shape[1]

    @property
    def unknown_target_rank(self):
        return self.Q.shape[1]-self.Q.shape[0]

    @property
    def map_bytes(self):
        return self.P.nbytes+self.Q.nbytes+self.origin.nbytes

    @property
    def digest(self):
        h=sha256(json.dumps((self.kind,self.requested_rank,self.fraction,
                            self.P.shape,self.Q.shape),separators=(",",":")).encode())
        for a in (self.P,self.Q,self.origin):
            h.update(a.tobytes())
        return h.hexdigest()

    def predict(self,x):
        """Mean/affine-origin-filled candidate approximation, not a fact."""
        a=np.asarray(x,dtype=float)
        if a.shape[-1]!=self.P.shape[0]or not np.isfinite(a).all():
            raise ValueError("finite source width")
        return (a@self.P)@self.Q+self.origin

    def project(self,x):
        a=np.asarray(x,dtype=float)
        if a.shape!=(self.P.shape[0],)or not np.isfinite(a).all():
            raise ValueError("one finite source vector")
        z=a@self.P
        full=z@self.Q+self.origin
        return OverlapProjection(tuple(map(float,z)),tuple(map(float,full)),
                                 self.unknown_target_rank,self.digest)

    def target_parts(self,Y):
        """Decompose separately observed target residual versus affine origin.

        Return its measured coordinates in the model's overlap and its
        unknown-to-this-map complement. This function requires target data;
        it is an evaluation/observation tool, not a prediction of complement.
        """
        y=np.asarray(Y,dtype=float)
        if y.shape[-1]!=self.Q.shape[1]or not np.isfinite(y).all():
            raise ValueError("finite target width")
        residual=y-self.origin
        known=residual@self.Q.T
        unknown=residual-known@self.Q
        return known,unknown


def fit_family(X,Y,groups,*,ranks=(2,4,6),fractions=FRACTIONS,kind="ridge"):
    """Build bounded candidate family on identical weighted FIT rows.

    With A=sqrt(w)*(X-mu_x), B=sqrt(w)*(Y-mu_y), minimize
    ||A M-B||² + lambda ||M||² subject to rank(M)<=k.
    Whiten by the square root of A.T A + lambda I; truncate the SVD
    in the objective's weighted coordinates, not arbitrary regression
    matrix Frobenius norm. SVD of A handles rank-zero directions for
    lambda=0 with the minimal-norm solution. Strictly positive lambda
    does not create an observation in a source nullspace.
    """
    x,y,g=_arrays(X,Y,groups)
    _check_rank_policy(x,y,ranks,fractions,kind)
    return _fit_family_arrays(x,y,g,ranks,fractions,kind,RankMap)


def _check_rank_policy(x,y,ranks,fractions,kind):
    maxrank=min(x.shape[1],y.shape[1])
    if (kind not in ("ridge","isometry")or type(ranks)is not tuple
        or not 0<len(ranks)<=16 or len(set(ranks))!=len(ranks)
        or any(type(k)is not int or not 1<=k<=maxrank for k in ranks)
        or type(fractions)is not tuple or not 0<len(fractions)<=16
        or len(set(fractions))!=len(fractions)
        or any(not np.isfinite(f)or not 0<=f<=1 for f in fractions)):
        raise ValueError("bounded rank and ridge policy")
    if kind=="isometry"and fractions!=(0.,):
        raise ValueError("isometry does not use ridge lambda")


def _fit_family_arrays(x,y,g,ranks,fractions,kind,factory,basis_guard=None):
    """Single exact numerical path; factory chooses validated maps or CV factors."""
    w=_group_weights(g);xc=w@x;yc=w@y
    A=(x-xc)*np.sqrt(w)[:,None];B=(y-yc)*np.sqrt(w)[:,None]
    models={}
    if kind=="isometry":
        U,S,Vt=np.linalg.svd(A.T@B,full_matrices=False)
        effective=int(np.sum(S>1e-12*S[0]))if S[0]>1e-14 else 0
        if basis_guard is not None:
            r=min(max(ranks),effective);basis_guard(U[:,:r],Vt[:r])
        for k in ranks:
            r=min(k,effective);P=U[:,:r];Q=Vt[:r]
            models[k,0.]=factory(P,Q,yc-(xc@P)@Q,kind,k,0.)
        return models
    u,s,vt=np.linalg.svd(A,full_matrices=False)
    threshold=np.finfo(np.float64).eps*max(A.shape)*(s[0]if len(s)else 0)
    active=s>threshold
    s=s[active];V=vt[active].T;UB=u[:,active].T@B
    scale=float(np.sum(s*s)/x.shape[1])
    for f in fractions:
        if len(s)==0 or scale<1e-14:
            if basis_guard is not None:
                basis_guard(None,np.zeros((0,y.shape[1])))
            for k in ranks:
                models[k,f]=factory(np.zeros((x.shape[1],0)),np.zeros((0,y.shape[1])),
                                   yc,kind,k,float(f))
            continue
        denom=np.sqrt(s*s+f*scale)
        Z=(s/denom)[:,None]*UB
        Uz,Sz,Vz=np.linalg.svd(Z,full_matrices=False)
        effective=int(np.sum(Sz>1e-12*Sz[0]))if Sz[0]>1e-14 else 0
        if basis_guard is not None:
            basis_guard(None,Vz[:min(max(ranks),effective)])
        for k in ranks:
            r=min(k,effective)
            P=(V/denom)@(Uz[:,:r]*Sz[:r]);Q=Vz[:r]
            models[k,f]=factory(P,Q,yc-(xc@P)@Q,kind,k,float(f))
    return models


@dataclass(frozen=True)
class RankSelection:
    per_rank:tuple[RankMap,...]
    best_rank:RankMap
    one_se_rank:RankMap
    fit_group_scores:tuple[tuple[int,float,float,float],...]
    fit_group_count:int
    execution_permitted:bool=field(default=False,init=False)


def select_rank_family(X,Y,groups,*,ranks=(2,4,6),fractions=FRACTIONS,kind="ridge"):
    """Select rank/fraction by whole-FIT-group holdout, never CAL or HELD.

    A second predeclared compact rule chooses the smallest requested rank
    whose FIT mean loss is within one group-level SE of the minimum. The
    SE is only a heuristic for model complexity, not a probability claim.
    """
    x,y,g=_arrays(X,Y,groups)
    unique=sorted(set(g))
    if len(unique)<3:
        raise ValueError("three independent fit groups for selection")
    losses={(k,f):[]for k in ranks for f in fractions}
    for group in unique:
        keep=g!=group
        maps=fit_family(x[keep],y[keep],g[keep],ranks=ranks,fractions=fractions,kind=kind)
        for key,m in maps.items():
            error=m.predict(x[~keep])-y[~keep]
            losses[key].append(float(np.mean(error**2)))
    best_fractions={}
    scored=[]
    for k in ranks:
        f=min(fractions,key=lambda f:float(np.mean(losses[k,f])))
        best_fractions[k]=f
        a=np.asarray(losses[k,f])
        scored.append((k,float(f),float(np.mean(a)),float(np.std(a,ddof=1)/np.sqrt(len(a)))))
    best=min(scored,key=lambda v:(v[2],v[0]))
    one_se=min((r for r in scored if r[2]<=best[2]+best[3]),key=lambda v:v[0])
    # Fit the exact selected fractions on all FIT groups; no CAL contact.
    full=fit_family(x,y,g,ranks=ranks,fractions=tuple(sorted(set(best_fractions.values()))),kind=kind)
    maps=tuple(full[k,best_fractions[k]]for k in ranks)
    byrank={m.requested_rank:m for m in maps}
    return RankSelection(maps,byrank[best[0]],byrank[one_se[0]],tuple(scored),len(unique))
