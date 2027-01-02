"""GEO06: same source coordinates, context-dependent curvature lenses.

Each anchor defines a metric on an explicitly supported local chart. A fixed
simplex context combines squared metrics, not latent points or source facts.
The usable domain is the intersection of chart domains with strictly positive
context share. Unknown/out-of-chart contexts refuse; exactly zero share does
not require that chart. HKB/source coordinates are not modified.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .geometry import (ProductChart, EffectBatch,_readonly,_finite,_contexts,_ids,_fit_positive,_no_collapse,_flat_d2)
from .learned_orientation import _batch_digest


def _common_inputs(left,right,context,width,anchors):
    left=_finite(left,'left coordinate');right=_finite(right,'right coordinate');context=_contexts(context,anchors)
    if left.ndim<1 or right.ndim<1 or left.shape[-1]!=width or right.shape[-1]!=width:raise ValueError('coordinate width mismatch')
    shape=np.broadcast_shapes(left.shape[:-1],right.shape[:-1],context.shape[:-1])
    return (np.broadcast_to(left,shape+(width,)).reshape(-1,width),np.broadcast_to(right,shape+(width,)).reshape(-1,width),np.broadcast_to(context,shape+(anchors,)).reshape(-1,anchors),shape)


def _validate_fit(batch:EffectBatch):
    k=batch.context.shape[1]
    if not np.array_equal(batch.context,np.eye(k)[np.argmax(batch.context,axis=1)]):raise ValueError('curvature FIT needs pure observed anchors')
    for a in range(k):
        if len({g for g,v in zip(batch.source_groups,batch.context[:,a]) if v==1})<2:raise ValueError('unidentified anchor curvature: insufficient source groups')


def _fit_small_positive(design,target,ridge,floor):
    # Tiny active-set enumeration solves the same strictly-convex ridge problem
    # exactly enough for numerical KKT checks, even for near-collinear/duplicate
    # curved+Euclidean features. Do not handicap the richer baseline with a
    # slow coordinate-descent convergence tolerance.
    if not math.isfinite(ridge) or ridge<=0 or not math.isfinite(floor) or floor<=0:raise ValueError('positive ridge/floor required')
    p=design.shape[1]
    if p>10:return _fit_positive(design,target,np.ones(p),ridge,floor)
    gram=design.T@design+ridge*np.eye(p);rhs=design.T@target+ridge
    unconstrained=np.linalg.solve(gram,rhs)
    if np.all(unconstrained>=floor):return unconstrained
    best=None
    for mask in range(1<<p):
        active=np.array([(mask>>j)&1 for j in range(p)],dtype=bool);free=~active
        w=np.full(p,floor)
        if np.any(free):w[free]=np.linalg.solve(gram[np.ix_(free,free)],rhs[free]-gram[np.ix_(free,active)]@w[active])
        if np.any(w<floor-1e-10):continue
        w=np.maximum(w,floor);grad=gram@w-rhs
        tol=1e-8*(1+np.max(np.abs(rhs)))
        if np.any(grad[active]<-tol) or np.any(np.abs(grad[free])>tol):continue
        objective=.5*w@gram@w-rhs@w
        if best is None or objective<best[0]:best=(objective,w)
    if best is None:raise RuntimeError('positive ridge KKT solution not found')
    return best[1]


def _fit_row(features,batch,mask,ridge,floor,*,require_rank=True):
    w=np.sqrt(batch.group_weights()[mask]); d=features*w[:,None]
    if require_rank and np.linalg.matrix_rank(d)<d.shape[1]:raise ValueError('unidentified local weights')
    return _fit_small_positive(d,batch.effect_squared[mask]*w,ridge,floor)


def _meta(weights,columns,source_version,evidence_ids,evidence_digest,floor):
    weights=_finite(weights,'metric weights')
    if weights.ndim!=2 or len(weights)==0 or weights.shape[1]!=columns or not math.isfinite(floor) or floor<=0 or np.any(weights<floor):raise ValueError('strictly positive context factor weights required')
    if not isinstance(source_version,str) or not source_version.strip():raise ValueError('source version required')
    if not isinstance(evidence_digest,str) or len(evidence_digest)!=64 or any(c not in '0123456789abcdef' for c in evidence_digest):raise ValueError('FIT evidence digest required')
    return _readonly(weights),_ids(evidence_ids)


def _finish(result,left,right,shape):
    result=_finite(result,'contextual squared distance')
    if np.any(result<0):raise ValueError('numerical distance positivity violated')
    return _no_collapse(result,left,right).reshape(shape)


@dataclass(frozen=True,eq=False)
class ConditionalCurvatureMetric:
    charts:tuple[ProductChart,...] # one per context anchor
    weights:np.ndarray
    source_version:str
    evidence_ids:tuple[str,...]
    evidence_digest:str
    floor:float=1e-5

    def __post_init__(self):
        charts=tuple(self.charts)
        if not charts or any(c.dims!=charts[0].dims for c in charts):raise ValueError('one shared coordinate layout required')
        w,ids=_meta(self.weights,len(charts[0].dims),self.source_version,self.evidence_ids,self.evidence_digest,self.floor)
        if len(w)!=len(charts):raise ValueError('one chart and weight row per anchor')
        object.__setattr__(self,'charts',charts);object.__setattr__(self,'weights',w);object.__setattr__(self,'evidence_ids',ids)

    @property
    def dims(self):return self.charts[0].dims

    @property
    def numeric_nbytes(self):return self.weights.nbytes+8*(len(self.charts)*len(self.dims)+len(self.dims)+1)

    @property
    def signatures(self):return tuple(c.curvatures for c in self.charts)

    @classmethod
    def fit(cls,dims,signatures,batch:EffectBatch,*,ridge=.001,floor=1e-5):
        _validate_fit(batch);charts=tuple(ProductChart(tuple(dims),tuple(s)) for s in signatures)
        if len(charts)!=batch.context.shape[1]:raise ValueError('one signature per anchor')
        rows=[]
        for a,chart in enumerate(charts):
            mask=batch.context[:,a]==1
            f=chart.squared_components(batch.left[mask],batch.right[mask])
            rows.append(_fit_row(f,batch,mask,ridge,floor))
        return cls(charts,np.stack(rows),batch.source_version,batch.evidence_ids,_batch_digest(batch),floor)

    def squared_distance(self,left,right,context,*,source_version:str):
        if source_version!=self.source_version:raise ValueError('stale conditional curvature source version')
        l,r,c,shape=_common_inputs(left,right,context,sum(self.dims),len(self.charts))
        out=np.zeros(len(l))
        # Shared signature evaluated once for rows requiring any of its anchors.
        for chart in dict.fromkeys(self.charts):
            ids=[a for a,x in enumerate(self.charts) if x==chart]
            mask=np.any(c[:,ids]>0,axis=1)
            if not np.any(mask):continue
            f=chart.squared_components(l[mask],r[mask]); w=c[mask][:,ids]@self.weights[ids]
            out[mask]+=np.sum(f*w,axis=-1)
        return _finish(out,l,r,shape)


@dataclass(frozen=True,eq=False)
class GlobalHybridMetric:
    """Strong global-chart comparator with extra context Euclidean corrections.

    A single common curvature signature applies to all contexts. Extra positive
    Euclidean terms on all but the last factor spend the available parameter
    budget to let contexts soften curvature. For 3 anchors × 3 factors the
    numerical payload equals conditional curvature exactly.
    """
    chart:ProductChart
    weights:np.ndarray
    source_version:str
    evidence_ids:tuple[str,...]
    evidence_digest:str
    floor:float=1e-5

    def __post_init__(self):
        f=len(self.chart.dims);w,ids=_meta(self.weights,2*f-1,self.source_version,self.evidence_ids,self.evidence_digest,self.floor)
        object.__setattr__(self,'weights',w);object.__setattr__(self,'evidence_ids',ids)

    @property
    def numeric_nbytes(self):return self.weights.nbytes+8*(2*len(self.chart.dims)+1)

    @staticmethod
    def features(chart,l,r):
        primary=chart.squared_components(l,r)
        # Reuse already-computed flat distances, never charge the baseline for
        # unnecessary duplicate curvature evaluation.
        extra=[]
        for j,(x,y,k) in enumerate(zip(chart.blocks(l),chart.blocks(r),chart.curvatures)):
            if j==len(chart.dims)-1:break
            extra.append(primary[...,j] if k==0 else _flat_d2(x,y))
        return np.concatenate((primary,np.stack(extra,axis=-1)),axis=-1) if extra else primary

    @classmethod
    def fit(cls,chart,batch,*,ridge=.001,floor=1e-5):
        _validate_fit(batch);rows=[]
        for a in range(batch.context.shape[1]):
            mask=batch.context[:,a]==1
            # Exact duplicates for all-flat combinations remain a legitimate
            # richer-parameter control; ridge handles nonidentifiable individual
            # coefficients. Only their summed positive metric weight matters.
            f=cls.features(chart,batch.left[mask],batch.right[mask]);rows.append(_fit_row(f,batch,mask,ridge,floor,require_rank=False))
        return cls(chart,np.stack(rows),batch.source_version,batch.evidence_ids,_batch_digest(batch),floor)

    def squared_distance(self,left,right,context,*,source_version:str):
        if source_version!=self.source_version:raise ValueError('stale global curvature source version')
        l,r,c,shape=_common_inputs(left,right,context,self.chart.width,len(self.weights));f=self.features(self.chart,l,r)
        return _finish(np.sum(f*(c@self.weights),axis=-1),l,r,shape)


@dataclass(frozen=True,eq=False)
class SplitEuclideanMetric:
    """Equal-byte Euclidean comparator with twice as many positive factor weights.

    Each fixed input factor is bisected (deterministic, no extra fitted axes).
    Spend all curvature parameter slots on extra local Euclidean anisotropy.
    At 3 contexts/3 factors this has precisely the same numerical payload.
    """
    dims:tuple[int,...]
    weights:np.ndarray
    source_version:str
    evidence_ids:tuple[str,...]
    evidence_digest:str
    floor:float=1e-5

    def __post_init__(self):
        dims=tuple(self.dims)
        if not dims or any(not isinstance(d,int) or isinstance(d,bool) or d<2 for d in dims):raise ValueError('bisected factors require at least two coordinates')
        w,ids=_meta(self.weights,2*len(dims),self.source_version,self.evidence_ids,self.evidence_digest,self.floor)
        object.__setattr__(self,'dims',dims);object.__setattr__(self,'weights',w);object.__setattr__(self,'evidence_ids',ids)

    @property
    def numeric_nbytes(self):return self.weights.nbytes+8*(len(self.dims)+1)

    @staticmethod
    def features(dims,l,r):
        pieces=tuple(v for d in dims for v in (d//2,d-d//2))
        return ProductChart(pieces,(0.,)*len(pieces)).squared_components(l,r)

    @classmethod
    def fit(cls,dims,batch,*,ridge=.001,floor=1e-5):
        _validate_fit(batch);rows=[]
        for a in range(batch.context.shape[1]):
            mask=batch.context[:,a]==1;f=cls.features(dims,batch.left[mask],batch.right[mask]);rows.append(_fit_row(f,batch,mask,ridge,floor))
        return cls(tuple(dims),np.stack(rows),batch.source_version,batch.evidence_ids,_batch_digest(batch),floor)

    def squared_distance(self,left,right,context,*,source_version:str):
        if source_version!=self.source_version:raise ValueError('stale split Euclidean source version')
        l,r,c,shape=_common_inputs(left,right,context,sum(self.dims),len(self.weights));f=self.features(self.dims,l,r)
        return _finish(np.sum(f*(c@self.weights),axis=-1),l,r,shape)
