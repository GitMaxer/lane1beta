"""Finite source-group calibration for inferred (not observed) geometry."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


def group_weights(groups):
    g=np.asarray(groups)
    if g.ndim!=1 or not g.size:raise ValueError("nonempty source groups")
    _,inv,counts=np.unique(g,return_inverse=True,return_counts=True)
    return 1/(counts[inv]*len(counts))


def rank_group_max(scores, groups, level=.9):
    """Split-conformal order statistic over whole calibration groups."""
    scores=np.asarray(scores,float);groups=np.asarray(groups)
    if scores.shape!=groups.shape or scores.ndim!=1 or not len(scores) or not np.isfinite(scores).all() or np.any(scores<0) or not 0<level<1:
        raise ValueError("finite nonnegative aligned calibration scores")
    maxima=np.sort([np.max(scores[groups==g]) for g in np.unique(groups)])
    k=math.ceil((len(maxima)+1)*level)
    return (float(maxima[k-1]) if k<=len(maxima) else math.inf,k,len(maxima))


def motion_gate(x):
    x=np.asarray(x,float)
    if x.ndim!=2 or x.shape[1]!=12 or not np.isfinite(x).all():raise ValueError("12D invariant source view")
    return np.sqrt(np.mean(x[:,:8]**2,axis=1))


def _cov(r,g,kind):
    d=r.shape[1];m=(r*group_weights(g)[:,None]).T@r
    v=max(float(np.trace(m)/d),1e-6)
    if kind=='sphere':m=v*np.eye(d)
    elif kind=='diag':m=np.diag(np.diag(m))
    elif kind=='block3':
        m=m*(np.arange(d)[:,None]//3==np.arange(d)[None,:]//3)
    elif kind!='full':raise ValueError("covariance shape")
    return .9*(m+m.T)*.5+.1*v*np.eye(d)+1e-6*np.eye(d)


@dataclass(frozen=True)
class ResidualShape:
    packed:tuple
    threshold:float|None
    mode:str
    coeffs:int

    def __post_init__(self):
        arr=tuple(np.array(c,float,copy=True) for c in self.packed)
        if len(arr) not in (1,2) or (self.threshold is None)!=(len(arr)==1):raise ValueError("shape gate")
        if self.threshold is not None and not np.isfinite(self.threshold):raise ValueError("finite gate")
        if sum(a.size for a in arr)!=self.coeffs:raise ValueError("shape coefficient budget")
        for a in arr:
            if a.ndim!=1 or not np.isfinite(a).all():raise ValueError("finite shape")
            np.linalg.cholesky(self._unpack(a))
            a.flags.writeable=False
        object.__setattr__(self,"packed",arr)

    def _unpack(self,a):
        kind=self.mode.rsplit('_',1)[1]
        if kind=='sphere':
            if a.shape!=(1,):raise ValueError("sphere width")
            return a[0]*np.eye(12)
        if kind=='diag':
            if a.shape!=(12,):raise ValueError("diagonal width")
            return np.diag(a)
        if kind=='full':ix=np.tril_indices(12)
        elif kind=='block3':
            ix=np.where((np.arange(12)[:,None]//3==np.arange(12)[None,:]//3)&(np.arange(12)[:,None]>=np.arange(12)[None,:]))
        else:raise ValueError("shape mode")
        if a.shape!=(len(ix[0]),):raise ValueError("covariance width")
        m=np.zeros((12,12));m[ix]=a;m[ix[::-1]]=a
        return m

    @property
    def cov(self):
        return tuple(self._unpack(a) for a in self.packed)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.packed)+(8 if self.threshold is not None else 0)

    def cells(self,x):
        gate=motion_gate(x)
        return np.zeros(len(gate),int) if self.threshold is None else (gate>self.threshold).astype(int)

    def predicted_region(self,x,radius):
        """Uncertainty geometry from source only; target remains unobserved.

        Returned cells select packed covariance, coordinate envelopes are
        conservative bounding boxes, not the ellipsoid itself. No guarantee
        is asserted for unsupported/OOD queries. Insufficient calibration
        (infinite radius) refuses finite geometry rather than clipping.
        """
        if not np.isfinite(radius) or radius<=0:raise ValueError("finite positive calibrated radius")
        cells=self.cells(x);diag=np.empty((len(cells),12));logvol=np.empty(len(cells))
        for k,c in enumerate(self.cov):
            ix=cells==k
            if np.any(ix):
                diag[ix]=radius*np.sqrt(np.diag(c))
                logvol[ix]=6*math.log(math.pi)-math.lgamma(7)+12*math.log(radius)+np.linalg.slogdet(c)[1]*.5
        return cells,diag,logvol

    def statistics(self,x,residual):
        r=np.asarray(residual,float);cells=self.cells(x)
        if r.shape!=(len(cells),12) or not np.isfinite(r).all():raise ValueError("observed residual row shape")
        scores=np.empty(len(r));logdet=np.empty(len(r));diag=np.empty_like(r)
        for k,c in enumerate(self.cov):
            ix=cells==k
            if not np.any(ix):continue
            u=np.linalg.cholesky(c)
            scores[ix]=np.linalg.norm(np.linalg.solve(u,r[ix].T),axis=0)
            logdet[ix]=2*np.sum(np.log(np.diag(u)))
            diag[ix]=np.sqrt(np.diag(c))
        return scores,logdet,diag


def fit_shape(mode,x,r,groups):
    r=np.asarray(r,float);g=np.asarray(groups);gate=motion_gate(x)
    if r.shape!=(len(gate),12) or g.shape!=(len(gate),) or not np.isfinite(r).all():raise ValueError("aligned FIT residuals")
    lookup={'global_sphere':('sphere',False,1),'global_diag':('diag',False,12),
            'global_block3':('block3',False,24),'global_full':('full',False,78),
            'conditional_sphere':('sphere',True,2),'conditional_diag':('diag',True,24),
            'conditional_full':('full',True,156)}
    kind,conditional,coeffs=lookup[mode];c=None
    if conditional:
        # weighted median avoids overcounting a participant with extra rows.
        ix=np.argsort(gate,kind='stable')
        c=float(gate[ix[np.searchsorted(np.cumsum(group_weights(g)[ix]),.5)]])
        cells=(gate>c).astype(int)
        if len(np.unique(cells))!=2 or any(len(np.unique(g[cells==i]))<3 for i in (0,1)):raise ValueError("unsupported conditional cell")
    else:cells=np.zeros(len(gate),int)
    def pack(m):
        if kind=='sphere':return m.diagonal()[:1]
        if kind=='diag':return m.diagonal()
        if kind=='full':return m[np.tril_indices(12)]
        ix=np.where((np.arange(12)[:,None]//3==np.arange(12)[None,:]//3)&(np.arange(12)[:,None]>=np.arange(12)[None,:]))
        return m[ix]
    return ResidualShape(tuple(pack(_cov(r[cells==k],g[cells==k],kind)) for k in range(2 if conditional else 1)),c,mode,coeffs)


def nearest_distance(train,query):
    train=np.asarray(train,float);query=np.asarray(query,float)
    if train.ndim!=2 or query.ndim!=2 or train.shape[1]!=query.shape[1] or not len(train) or not np.isfinite(train).all() or not np.isfinite(query).all():raise ValueError("finite source support")
    return np.sqrt(np.min(np.sum((query[:,None,:]-train[None,:,:])**2,2),1))


def coverage(scores,groups,q,omit,accept=None):
    s=np.asarray(scores,float);g=np.asarray(groups);o=np.asarray(omit,bool)
    a=np.ones(len(s),bool) if accept is None else np.asarray(accept,bool)
    if s.shape!=g.shape or s.shape!=o.shape or s.shape!=a.shape:raise ValueError("coverage inventory")
    hit=s<=q
    def rows(ix):
        ix=ix&a
        return float(np.mean(hit[ix])) if np.any(ix) else None
    def actors(ix):
        ix=ix&a;u=np.unique(g[ix])
        return (sum(bool(np.all(hit[ix&(g==v)])) for v in u),len(u))
    return dict(row=rows(np.ones(len(s),bool)),known_row=rows(~o),omitted_row=rows(o),
                known_group=actors(~o),all_group=actors(np.ones(len(s),bool)),
                accepted=int(a.sum()),count=len(a),omitted_accepted=int(np.sum(a&o)),omitted_count=int(o.sum()),
                full_actor_accept=sum(bool(np.all(a[g==v])) for v in np.unique(g)))
