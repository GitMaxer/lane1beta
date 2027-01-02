"""Explicit context-scoped transport composition, not graph search.

The caller supplies adjacent chart maps from separately qualified overlap
observations. Cycle discrepancy is a diagnostic only: a nonzero holonomy may
be legitimate on a curved manifold. This component assumes flat, rigid chart
transitions within one scope/context and never resolves or asserts HKB facts.
"""
from dataclasses import dataclass
from typing import Mapping
import numpy as np
from .region import SourcePin,_frozen

@dataclass(frozen=True)
class Transport:
    scope: str
    context: str
    start: str
    end: str
    rotation: np.ndarray
    shift: np.ndarray
    pins: tuple[SourcePin,...]

    def __post_init__(self):
        if not all(isinstance(s,str) and s for s in (self.scope,self.context,self.start,self.end)):
            raise ValueError('scope/context/chart')
        r,t=_frozen(self.rotation,2),_frozen(self.shift,1)
        if r.shape != (len(t),len(t)) or not np.allclose(r.T@r,np.eye(len(t)),atol=1e-10,rtol=0):
            raise ValueError('orthogonal map required')
        if not self.pins or not all(isinstance(p,SourcePin) for p in self.pins): raise ValueError('source pins required')
        pins=tuple(sorted(set(self.pins),key=lambda p:(p.source,p.version)))
        if len({p.source for p in pins})!=len(pins):raise ValueError('conflicting source pins')
        object.__setattr__(self,'rotation',r);object.__setattr__(self,'shift',t);object.__setattr__(self,'pins',pins)

    @property
    def dim(self):return len(self.shift)

    def qualify(self,versions:Mapping[str,str]):
        if any(versions.get(p.source)!=p.version for p in self.pins): raise ValueError('stale transport source')

    def apply(self,x,*,versions):
        self.qualify(versions)
        x=np.asarray(x,dtype=np.float64)
        if x.ndim not in (1,2) or x.shape[-1]!=self.dim or not np.isfinite(x).all():raise ValueError('valid coordinates required')
        y=x@self.rotation.T+self.shift
        if not np.isfinite(y).all():raise ValueError('transport overflow')
        return y

    def then(self,other):
        if (self.scope,self.context,self.end,self.dim)!=(other.scope,other.context,other.start,other.dim):raise ValueError('nonconforming transport')
        return Transport(self.scope,self.context,self.start,other.end,other.rotation@self.rotation,other.rotation@self.shift+other.shift,self.pins+other.pins)

    def inverse(self):
        return Transport(self.scope,self.context,self.end,self.start,self.rotation.T,-self.rotation.T@self.shift,self.pins)

    def reorient_region(self,region,*,versions):
        self.qualify(versions)
        if region.chart!=self.start or region.dim!=self.dim:raise ValueError('foreign region chart')
        # A transported region depends on both its original facts and mapping.
        from .region import Region
        r=region.reorient(self.end,self.rotation,self.shift)
        out=Region(r.chart,r.a,r.lo,r.hi,r.pins+self.pins)
        if any(versions.get(p.source)!=p.version for p in out.pins):raise ValueError('stale region source')
        return out


def compose(path):
    p=tuple(path)
    if not p or not all(isinstance(v,Transport) for v in p):raise ValueError('explicit path required')
    result=p[0]
    for t in p[1:]:result=result.then(t)
    return result


def discrepancy(a,b,*,versions):
    """Two explicit flat-context maps; norm bound for x with ||x|| <= radius.

    No graph exploration; no tolerance is guessed, and no agreement implies
    independent evidence unless the caller verifies the source groups.
    """
    if (a.scope,a.context,a.start,a.end,a.dim)!=(b.scope,b.context,b.start,b.end,b.dim):raise ValueError('noncomparable transport')
    a.qualify(versions);b.qualify(versions)
    return float(np.linalg.norm(a.rotation-b.rotation,ord=2)),float(np.linalg.norm(a.shift-b.shift))


def agreement(a,b,x,*,versions,tolerance):
    if not np.isfinite(tolerance) or tolerance<0:raise ValueError('finite tolerance required')
    discrepancy(a,b,versions=versions)
    # Direct discrepancy on a particular requested point is tighter than the
    # operator-norm bound, still not proof of correct latent alignment.
    u=a.apply(x,versions=versions);v=b.apply(x,versions=versions)
    error=np.linalg.norm(u-v,axis=-1)
    return error,error<=tolerance
