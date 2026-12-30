"""Triadic 128D microfields over the existing 64 HMCE category axes.

Three vertices encode negative, explicit neutral, positive independently per
facet. The full triangle supports mixed directions, and a separate mask keeps
unknown distinct from neutral or the centroid. Geometry is a candidate index,
never a source/identity/statement authorization or a native reader.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import math
import numpy as np
from ..hmce.schema import LABELS, INDEX, Profile

D = 64
if len(LABELS) != D:
    raise RuntimeError('microfield requires the pinned 64-label HMCE schema')


def _frozen(a, dtype):
    a = np.ascontiguousarray(a, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


VERTICES = _frozen([[-math.sqrt(3)/2., -.5], [0., 1.], [math.sqrt(3)/2., -.5]], np.float64)
_INV = _frozen(np.linalg.inv(np.column_stack((VERTICES, np.ones(3)))), np.float64)


def _name(x):
    if type(x) is not str or not x or len(x) > 256:
        raise ValueError('bounded nonempty opaque candidate/group name required')
    return x


def _mask(m):
    a = np.asarray(m)
    if a.shape != (D,) or a.dtype != np.bool_:
        raise ValueError('exact boolean known mask required')
    return a


def _points_to_weights(p):
    return np.column_stack((p, np.ones(len(p)))) @ _INV


@dataclass(frozen=True, eq=False)
class Microfield:
    """One compact two-coordinate orientation for each typed HMCE facet."""
    points: np.ndarray
    known: np.ndarray

    def __post_init__(self):
        p = np.asarray(self.points)
        k = _mask(self.known)
        if p.shape != (D, 2) or p.dtype.kind not in 'iuf' or not np.isfinite(p).all():
            raise ValueError('finite real [64,2] field required')
        p = p.astype(np.float64)
        if np.any(p[~k] != 0):
            raise ValueError('unobserved field must not carry hidden geometry')
        if np.any(np.abs(p[k]) > 1 + 1e-12):
            raise ValueError('facet outside bounded triangle')
        w = _points_to_weights(p[k])
        if np.any(w < -1e-12) or np.any(w > 1 + 1e-12):
            raise ValueError('facet outside triangle')
        object.__setattr__(self, 'points', _frozen(p, np.float64))
        object.__setattr__(self, 'known', _frozen(k, np.bool_))

    @classmethod
    def from_weights(cls, weights: Mapping):
        if not isinstance(weights, Mapping) or not weights.keys() <= INDEX.keys():
            raise ValueError('known HMCE facets only')
        points, known = np.zeros((D,2)), np.zeros(D, dtype=bool)
        for name, value in weights.items():
            a = np.asarray(value)
            if a.shape != (3,) or a.dtype.kind not in 'iuf' or not np.isfinite(a).all():
                raise ValueError('three finite real barycentric weights required')
            a = a.astype(np.float64)
            if np.any(a < 0) or np.any(a > 1) or abs(float(a.sum())-1.) > 1e-12:
                raise ValueError('simplex weights must be nonnegative and sum to one')
            i = INDEX[name]; points[i] = a @ VERTICES; known[i] = True
        return cls(points, known)

    @classmethod
    def from_profile(cls, profile: Profile):
        if type(profile) is not Profile:
            raise TypeError('validated HMCE Profile required')
        # Preserve a specified neutral separately from omission. A scalar p
        # traverses the negative-neutral or neutral-positive edge; full learned
        # mixtures can occupy the interior through from_weights/fit_attractor.
        weights = {}
        for name,p in profile.categories:
            weights[name] = (max(0.,1.-2*p), 1.-abs(2*p-1.), max(0.,2*p-1.))
        return cls.from_weights(weights)

    def weights(self, name):
        i = INDEX[name]
        if not self.known[i]:
            return None
        w = np.clip(_points_to_weights(self.points[i:i+1])[0],0,1)
        return tuple(float(x) for x in w / w.sum())

    @property
    def vector(self):
        """128D geometric memory payload; always transport the known mask too."""
        return self.points.reshape(-1)

    def distance(self, other):
        """Query-directed distance and coverage; no overlap means no score."""
        if type(other) is not Microfield:
            raise TypeError('microfield required')
        query_n = int(self.known.sum()); overlap = self.known & other.known
        n = int(overlap.sum())
        if not n:
            return None, 0., 0
        squared = np.square(self.points[overlap] - other.points[overlap]).sum(axis=1)
        # Maximum squared distance between unit equilateral vertices is 3.
        return float(np.clip(squared.mean()/3.,0,1)), n/query_n, n


@dataclass(frozen=True, eq=False)
class Attractor:
    name: str
    field: Microfield
    support: np.ndarray

    def __post_init__(self):
        _name(self.name)
        if type(self.field) is not Microfield:
            raise TypeError('microfield required')
        a = np.asarray(self.support)
        if a.shape != (D,) or a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a>4096):
            raise ValueError('bounded integer support per facet required')
        if np.any(self.field.known & (a < 1)):
            raise ValueError('known attractor facet requires support')
        object.__setattr__(self,'support',_frozen(a,np.int64))


def fit_attractor(name, observations, *, min_groups=2):
    """Fit a group-balanced local centroid of declared typed observations.

    Inputs are pairs (declared group, Microfield). Each group contributes one
    mean per observed facet; exact duplicate field copies do not reweight it.
    No source authentication or factual authority follows from this fit.
    """
    _name(name)
    if type(min_groups) is not int or not 1<=min_groups<=4096:
        raise ValueError('bounded independent group threshold')
    if not isinstance(observations,(tuple,list)) or not 1<=len(observations)<=4096:
        raise ValueError('bounded observations required')
    groups={}
    for group,field in observations:
        _name(group)
        if type(field)is not Microfield:
            raise TypeError('typed microfield required')
        key=(field.points.tobytes(),field.known.tobytes())
        groups.setdefault(group,{})[key]=field
    averages=[];masks=[]
    for group in sorted(groups):
        fs=groups[group]; vals=[fs[key] for key in sorted(fs)]
        pts=np.stack([f.points for f in vals]); valid=np.stack([f.known for f in vals]); count=valid.sum(0)
        m=count>0; avg=np.zeros((D,2));avg[m]=pts[:,m].sum(0)/count[m,None]
        averages.append(avg);masks.append(m)
    s=np.stack(masks).sum(0); p=np.zeros((D,2)); k=s>=min_groups
    p[k]=np.stack(averages).sum(0)[k]/s[k,None]
    return Attractor(name,Microfield(p,k),s)


def rank_attractors(query, bank, *, limit=8):
    """Candidate shortlist only, ordered by coverage then local distance."""
    if type(query)is not Microfield or type(limit)is not int or not 1<=limit<=4096:
        raise ValueError('validated query and positive bounded limit required')
    if not isinstance(bank,(tuple,list)) or len(bank)>4096 or any(type(a)is not Attractor for a in bank) or len({a.name for a in bank})!=len(bank):
        raise ValueError('bounded unique attractor bank required')
    candidates=[]
    for a in bank:
        d,c,n=query.distance(a.field)
        if d is not None:
            candidates.append((a.name,c,d,n))
    return tuple(sorted(candidates,key=lambda x:(-x[1],x[2],x[0]))[:limit])
