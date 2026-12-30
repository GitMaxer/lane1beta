"""Geometry-only scalar certificates for opt-in exact content search.

All retained hits use original SVD; no inverse or decoded fields retained.
Conservative IEEE FP64 arithmetic bounds are assumptions of this experiment,
not an arbitrary backend/precision guarantee. Failed certificates use exact.
"""
from __future__ import annotations
from dataclasses import dataclass,field,InitVar
import numpy as np
from .contract import require
from ..microfield.geometry import VERTICES
from .sealed_read import SealedMemory
from .content_search import distance
from .superposition import TOL,_field

def _gamma(n):
    e=np.finfo(np.float64).eps
    return n*e/(1-n*e)

def left_bound(a):
    w,n=a.shape
    if not (0<n<=w and w<=512 and np.isfinite(a).all()):return None
    try:dual=np.linalg.solve(a.T@a,a.T)
    except np.linalg.LinAlgError:return None
    if not np.isfinite(dual).all():return None
    eps=np.finfo(np.float64).eps
    norm=float(np.max(np.sum(np.abs(dual),axis=1)))/(1-_gamma(w))
    amax=float(np.max(np.abs(a)))
    if not np.isfinite(norm) or norm>1e6 or amax>1.:return None
    residual=dual@a-np.eye(n)
    dnorm=float(np.max(np.sum(np.abs(residual),axis=1)))/(1-_gamma(n))
    dnorm+=n*(_gamma(w)*norm*amax+eps*((1+_gamma(w))*norm*amax+1.))+1e-12
    if not np.isfinite(dnorm) or dnorm>=.5:return None
    return float(norm/(1-dnorm)*(1+1e-12)+1e-12)

def scalar_bound(page,slots,cue,level_weight,seed,bound):
    if type(bound) is not float or not np.isfinite(bound) or not 0. < bound <= 2.1e6:return None
    a=page.design(seed);b=page.vector
    try:z=np.linalg.solve(a.T@a,a.T@b)
    except np.linalg.LinAlgError:return None
    w,n=a.shape;eps=np.finfo(np.float64).eps;amax=float(np.max(np.abs(a)))
    if not np.isfinite(z).all():return None
    vmax=float(np.max(np.abs(b)))
    def rounding(xmax):
        scale=n*amax*xmax
        return _gamma(n)*scale + eps*((1+_gamma(n))*scale+vmax)+1e-12
    error_raw=bound*(float(np.max(np.abs(a@z-b)))+TOL+
                    rounding(float(np.max(np.abs(z))))+rounding(1+4*TOL))
    error_raw=error_raw*(1+1e-12)+1e-12
    if not np.isfinite(error_raw):return None
    error_p=4*(error_raw+2e-13)/(1-4*TOL-3e-13)+1e-12
    ordinal_error=0. if 63*error_raw<1-4*TOL else 1.
    error=(1-level_weight)*4.000000001*error_p+level_weight*ordinal_error+1e-10
    if not np.isfinite(error):return None
    # Vectorized approximation only. Retained exact scores still use SVD
    # and the original distance(); this value supplies only a lower bound.
    counts=np.array([slot.mask.bit_count() for slot in page.slots],dtype=np.int64)
    facets=np.array([i for slot in page.slots for i in slot.indices()],dtype=np.int64)
    owner=np.repeat(np.arange(len(page.slots)),counts)
    rows=z.reshape(-1,4);p=rows[:,:3]
    levels=rows[:,3]*63.;rounded=np.rint(levels)
    if (np.any(p < -TOL) or np.any(np.abs(p.sum(1)-1.)>TOL)
            or np.any(np.abs(levels-rounded)>TOL)
            or np.any(rounded<0) or np.any(rounded>63)):
        return None
    p=np.clip(p,0.,1.);p[p<1e-13]=0;p=p/p.sum(1,keepdims=True)
    cue_p=np.zeros((64,3));cue_level=np.zeros(64);cue_known=np.zeros(64,dtype=bool)
    for i,lev,weights in cue.rows:
        cue_p[i]=weights;cue_level[i]=lev;cue_known[i]=True
    selected_keys={slot.key for slot in slots}
    selected=np.array([slot.key in selected_keys for slot in page.slots],dtype=bool)
    shared=cue_known[facets]&selected[owner]
    idx=facets[shared];owners=owner[shared]
    diff=(p[shared]-cue_p[idx])@VERTICES
    scores=(1-level_weight)*np.sum(diff*diff,axis=1)/3.+level_weight*((rounded[shared]-cue_level[idx])/63.)**2
    count=np.bincount(owners,minlength=len(page.slots))
    sums=np.bincount(owners,weights=scores,minlength=len(page.slots))
    present=count[selected]
    if not len(present) or np.any(present==0):return None
    coverage=present/len(cue.rows)
    estimated=sums[selected]/present+1.-coverage
    return float(np.min(np.maximum(1.-coverage,estimated-error))),float(error)


@dataclass(frozen=True)
class SearchGeometry:
    """One scalar/layout. No page values or inverse stored."""
    seal: SealedMemory
    previous: InitVar[object] = None
    geometry_copy: InitVar[bool] = False
    _bounds: tuple=field(init=False,repr=False)
    _layouts: tuple=field(init=False,repr=False)
    reused: int=field(init=False)

    def __post_init__(self,previous,geometry_copy):
        require(type(self.seal) is SealedMemory,"sealed memory required")
        s=self.seal;m=s.memory
        require(m.current() and m.content_current() and m.pages is s._pages
                and s._generation==m.generation and s._epoch==m.epoch
                and s._namespace==m.owner._owner.namespace,"current sealed source required")
        require(previous is None or type(previous) is SearchGeometry,"previous geometry")
        require(type(geometry_copy) is bool,"explicit geometry-copy mode")
        old={}
        if (previous is not None and (previous.seal.memory.owner is m.owner or geometry_copy)
                and previous.seal.memory.width==m.width and previous.seal.memory.seed==m.seed
                and previous.seal._namespace==s._namespace):
            old=dict(zip(previous._layouts,previous._bounds,strict=True))
        bounds=[];layouts=[];reused=0
        for page,proof in zip(m.pages,s._proofs,strict=True):
            layout=proof[1];layouts.append(layout)
            if layout in old:bounds.append(old[layout]);reused+=1
            else:bounds.append(left_bound(page.design(m.seed)))
        require(m.current(),"stale source")
        object.__setattr__(self,"_bounds",tuple(bounds))
        object.__setattr__(self,"_layouts",tuple(layouts))
        object.__setattr__(self,"reused",reused)

    def reseal(self,new_seal):return SearchGeometry(new_seal,self)

    def reseal_copy(self,new_seal):
        """The bound is a function only of exact layout, width and seed."""
        return SearchGeometry(new_seal,self,True)
