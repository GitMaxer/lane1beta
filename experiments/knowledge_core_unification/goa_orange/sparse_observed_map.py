"""Structured observed-coordinate sparse downstream chart selection.

Coordinate blocks explicit; FIT participant-group omitted before BOTH
normalization and candidate rank/lambda scoring. Exhaustive bounded
subsets selected before independent CAL. No missing source coordinate
filled; reduced-rank target complement remains unknown. Numeric maps
have no fact/source/native execution authority.
"""
from __future__ import annotations

from dataclasses import dataclass,field
from hashlib import sha256
from itertools import combinations
import json
import numpy as np
from .benchmark_wisdm_interspace import weights,moments,fit_ridge
from .ridge_selection import CHOICES
from .reduced_rank_interspace import FRACTIONS,RankMap,_fit_family_arrays,fit_family
from .rank_selection_fast import _raw,_basis_guard

def _frozen(a):
    a=np.asarray(a,dtype="<f8")
    return np.frombuffer(a.tobytes(),dtype="<f8").reshape(a.shape)

@dataclass(frozen=True)
class SparseFitScore:
    blocks:tuple[int,...]
    coordinates:tuple[int,...]
    requested_rank:int
    fraction:float
    loss:float
    loss_se:float
    group_losses:tuple[float,...]=()

@dataclass(frozen=True)
class ObservedCoordinateProjection:
    status:str
    overlap_coordinates:tuple[float,...]=()
    target_basis:tuple[tuple[float,...],...]=()
    target_origin:tuple[float,...]=()
    target_mean:tuple[float,...]=()
    target_scale:tuple[float,...]=()
    unknown_target_rank:int=0
    map_digest:str|None=None
    execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True,eq=False)
class SparseObservedMap:
    full_source_width:int
    selected_blocks:tuple[int,...]
    selected_coordinates:tuple[int,...]
    model:RankMap
    source_mean:np.ndarray
    source_scale:np.ndarray
    target_mean:np.ndarray
    target_scale:np.ndarray
    fit_groups:tuple
    fit_score:SparseFitScore
    execution_permitted:bool=field(default=False,init=False)

    def __post_init__(self):
        if (type(self.model)is not RankMap or type(self.fit_score)is not SparseFitScore
            or self.fit_score.coordinates!=self.selected_coordinates or self.fit_score.blocks!=self.selected_blocks
            or self.fit_score.requested_rank!=self.model.requested_rank or self.fit_score.fraction!=self.model.fraction
            or tuple(sorted(set(self.fit_groups)))!=self.fit_groups or len(self.fit_groups)<5
            or tuple(sorted(set(self.selected_coordinates)))!=self.selected_coordinates
            or len(self.selected_coordinates)!=self.model.P.shape[0]
            or any(not 0<=i<self.full_source_width for i in self.selected_coordinates)):
            raise ValueError("exact explicit sparse input indices")
        for key,width in (("source_mean",len(self.selected_coordinates)),("source_scale",len(self.selected_coordinates)),
                          ("target_mean",self.model.Q.shape[1]),("target_scale",self.model.Q.shape[1])):
            a=_frozen(getattr(self,key))
            if a.shape!=(width,)or not np.isfinite(a).all()or (key.endswith("scale")and np.any(a<=0)):
                raise ValueError("finite exact sparse normalization")
            object.__setattr__(self,key,a)

    @property
    def map_bytes(self):
        # Numeric persistent serving payload: factors, affine origin,
        # explicit selected coordinate uint16 indices, scales. Metadata/
        # source receipts and actual HKB packets separate.
        index_bytes=0 if self.selected_coordinates==tuple(range(self.full_source_width))else 2*len(self.selected_coordinates)
        return self.model.map_bytes+sum(a.nbytes for a in (self.source_mean,self.source_scale,self.target_mean,self.target_scale))+index_bytes

    @property
    def digest(self):
        payload=(self.full_source_width,self.selected_blocks,self.selected_coordinates,self.model.digest,
                 self.fit_groups,(self.fit_score.requested_rank,self.fit_score.fraction,self.fit_score.loss,self.fit_score.loss_se))
        h=sha256(json.dumps(payload,separators=(",",":")).encode())
        for a in (self.source_mean,self.source_scale,self.target_mean,self.target_scale):h.update(a.tobytes())
        return h.hexdigest()

    def overlap(self,indices,values):
        """Actual supplied exact coordinate order, not an optional mask."""
        x=np.asarray(values,float)
        if tuple(indices)!=self.selected_coordinates or x.shape[-1:]!=(len(self.selected_coordinates),)or not np.isfinite(x).all():
            raise ValueError("missing or wrong observed sparse coordinates")
        return ((x-self.source_mean)/self.source_scale)@self.model.P

    def project_observed(self,indices,values):
        if self.model.effective_rank==0:return ObservedCoordinateProjection("rank_zero_no_overlap")
        try:z=self.overlap(indices,values)
        except (ValueError,TypeError):return ObservedCoordinateProjection("missing_sparse_coordinates")
        if z.ndim!=1:return ObservedCoordinateProjection("wrong_sparse_point_shape")
        return ObservedCoordinateProjection("sparse_numeric_candidate_only",tuple(map(float,z)),
            tuple(tuple(map(float,row))for row in self.model.Q),tuple(map(float,self.model.origin)),
            tuple(map(float,self.target_mean)),tuple(map(float,self.target_scale)),self.model.unknown_target_rank,self.digest)

    def diagnostic_full(self,indices,values):
        """Mean-filled target numeric diagnostic, NOT observed complement."""
        return (self.overlap(indices,values)@self.model.Q+self.model.origin)*self.target_scale+self.target_mean

@dataclass(frozen=True)
class SparseSelectionFamily:
    X:np.ndarray
    Y:np.ndarray
    groups:np.ndarray
    blocks:tuple[tuple[int,...],...]
    scores:dict
    source_mean:np.ndarray
    source_scale:np.ndarray
    target_mean:np.ndarray
    target_scale:np.ndarray
    full_matrix:np.ndarray
    full_origin:np.ndarray
    full_fraction:float
    variance_order:tuple[int,...]
    correlation_order:tuple[int,...]
    execution_permitted:bool=field(default=False,init=False)

    def candidates(self,nblocks,rank):
        return tuple(v for v in self.scores.values()if len(v.blocks)==nblocks and v.requested_rank==rank)

    def build(self,score):
        if self.scores.get((score.blocks,score.requested_rank))!=score:raise ValueError("exact FIT score member")
        idx=list(score.coordinates);x=(self.X[:,idx]-self.source_mean[idx])/self.source_scale[idx]
        y=(self.Y-self.target_mean)/self.target_scale
        m=fit_family(x,y,self.groups,ranks=(score.requested_rank,),fractions=(score.fraction,))[score.requested_rank,score.fraction]
        return SparseObservedMap(self.X.shape[1],score.blocks,score.coordinates,m,self.source_mean[idx],self.source_scale[idx],
                                 self.target_mean,self.target_scale,tuple(map(int,sorted(set(self.groups)))),score)

def fit_sparse_family(X,Y,g,blocks,*,sizes=(1,2,3),ranks=(1,2,3,4,6)):
    X,Y,g=np.asarray(X,float),np.asarray(Y,float),np.asarray(g);unique=sorted(set(g))
    if (X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y)or g.shape!=(len(X),)or g.dtype.kind not in "iu"or len(unique)<5
        or not 1<=X.shape[1]<=128 or not 1<=Y.shape[1]<=128 or not np.isfinite(X).all()or not np.isfinite(Y).all()
        or type(blocks)is not tuple or not 1<=len(blocks)<=8 or
        tuple(sorted(i for b in blocks for i in b))!=tuple(range(X.shape[1])) or
        any(type(b)is not tuple or not b or tuple(sorted(set(b)))!=b for b in blocks)
        or type(sizes)is not tuple or any(type(s)is not int or not 1<=s<=len(blocks)for s in sizes)
        or type(ranks)is not tuple or not ranks or len(set(ranks))!=len(ranks) or any(type(r)is not int or r<1 for r in ranks)):
        raise ValueError("bounded independent FIT blocks")
    sizes=tuple(sorted(set((*sizes,len(blocks)))))
    subsets={ids:tuple(sorted(i for b in ids for i in blocks[b]))
             for n in sizes for ids in combinations(range(len(blocks)),n)}
    rank_grid={ids:tuple(r for r in ranks if r<=min(len(idx),Y.shape[1],len(unique)-2))for ids,idx in subsets.items()}
    losses={(ids,r,float(f)):[]for ids,rr in rank_grid.items()for r in rr for f in FRACTIONS}
    full_losses={f:[]for f in CHOICES}
    # Independent FIT actor omitted from every data-dependent normalization.
    for u in unique:
        keep=g!=u;w=weights(g[keep]);xm,xs=moments(X[keep],w);ym,ys=moments(Y[keep],w)
        x=(X[keep]-xm)/xs;y=(Y[keep]-ym)/ys;vx=(X[~keep]-xm)/xs;vy=(Y[~keep]-ym)/ys
        for ids,idx in subsets.items():
            rr=rank_grid[ids]
            if not rr:continue
            columns=list(idx);maps=_fit_family_arrays(x[:,columns],y,g[keep],rr,FRACTIONS,"ridge",_raw,_basis_guard)
            for (r,f),(P,Q,t)in maps.items():
                err=(vx[:,columns]@P)@Q+t-vy
                losses[ids,r,float(f)].append(float(np.mean(err**2)))
        for f in CHOICES:
            M,t=fit_ridge(x,y,g[keep],f);full_losses[f].append(float(np.mean((vx@M+t-vy)**2)))
    scores={}
    for ids,rr in rank_grid.items():
        for r in rr:
            f=min(FRACTIONS,key=lambda f:float(np.mean(losses[ids,r,float(f)])))
            a=np.asarray(losses[ids,r,float(f)])
            scores[ids,r]=SparseFitScore(ids,subsets[ids],r,float(f),float(a.mean()),float(a.std(ddof=1)/np.sqrt(len(a))),tuple(map(float,a)))
    w=weights(g);xm,xs=moments(X,w);ym,ys=moments(Y,w);x=(X-xm)/xs;y=(Y-ym)/ys
    f=min(CHOICES,key=lambda f:float(np.mean(full_losses[f])));M,t=fit_ridge(x,y,g,f)
    # Strong simple FIT-only unsupervised and supervised block rankings.
    var=w@((X-xm)**2);cross=(x*np.sqrt(w)[:,None]).T@(y*np.sqrt(w)[:,None])
    vorder=tuple(sorted(range(len(blocks)),key=lambda i:(-float(np.sum(var[list(blocks[i])])),i)))
    corder=tuple(sorted(range(len(blocks)),key=lambda i:(-float(np.linalg.norm(cross[list(blocks[i])])),i)))
    return SparseSelectionFamily(X,Y,g,blocks,scores,xm,xs,ym,ys,M,t,float(f),vorder,corder)

def choose_sparse_control(family,nblocks,rank,*,method,seed=0):
    candidates=family.candidates(nblocks,rank)
    if not candidates:raise ValueError("FIT-supported sparse rank")
    if method=="best":
        score=min(candidates,key=lambda s:(s.loss,s.blocks,s.fraction))
    else:
        if method=="prefix":ids=tuple(range(nblocks))
        elif method=="variance":ids=tuple(sorted(family.variance_order[:nblocks]))
        elif method=="correlation":ids=tuple(sorted(family.correlation_order[:nblocks]))
        elif method=="random":ids=tuple(sorted(map(int,np.random.default_rng(seed).permutation(len(family.blocks))[:nblocks])))
        else:raise ValueError("fixed FIT control")
        score=family.scores[ids,rank]
    return family.build(score)

def dense_budget_control(family,budget):
    ids=tuple(range(len(family.blocks)));candidates=[]
    for (subset,rank),score in family.scores.items():
        if subset!=ids:continue
        model=family.build(score)
        if model.map_bytes<=budget:candidates.append(model)
    return min(candidates,key=lambda m:(m.fit_score.loss,m.map_bytes,m.fit_score.requested_rank))if candidates else None
