"""Detached order-sensitive typed input producer over observed numeric token views.

Learns opaque types from supervised source groups, never from token IDs in
the feature. A token-view match/repeat is evidence about the measurement,
not proof of a world identity, semantic role, or permission to write memory.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

D=64
_MODES=("stock_analog","ordered","topology","bag","ordered_shuffled",
        "topology_shuffled","ordered_recode","topology_recode")
_RECODE=tuple(np.random.default_rng(9987).permutation(D))


def _token_views(tokens):
    x=np.asarray(tokens,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=D or not 2<=len(x)<=32 or not np.isfinite(x).all():
        raise ValueError("two to 32 finite 64D token views required")
    if np.max(np.abs(x))>1e6 or np.min(np.linalg.norm(x,axis=1))<=1e-12:
        raise ValueError("bounded nonzero token views required")
    return x


def _unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def _cos(x):
    z=_unit(x)
    return np.clip(z@z.T,-1.,1.)


def _ordered(x):
    a=np.maximum(_cos(x),0.)**4
    np.fill_diagonal(a,0.)
    # Eight relative slots; linear partition of unity, not eight semantic axes.
    p=np.linspace(0,7,len(x)); w=np.maximum(1.-np.abs(p[:,None]-np.arange(8)[None,:]),0.)
    d=w.T@(np.ones_like(a)-np.eye(len(x)))@w
    return np.divide(w.T@a@w,d,out=np.zeros((8,8)),where=d>1e-12).ravel()


def _topology(x):
    """Repeat-support graph in occurrence order, with up to 8 supported slots.

    Fillers without a near-identical observed view are omitted from this lane.
    High cosine is a numeric heuristic, not established external identity.
    This lane intentionally loses absolute spacing; keep ordered view when
    spacing matters. Never silently reinterpret a blocked/over-budget graph.
    """
    s=_cos(x);np.fill_diagonal(s,-1.)
    keep=np.flatnonzero(np.max(s,axis=1)>=.90)
    if not 2<=len(keep)<=8:
        return None
    a=np.maximum(s[np.ix_(keep,keep)],0.)**4
    np.fill_diagonal(a,1.)
    out=np.zeros((8,8));out[:len(keep),:len(keep)]=a
    return out.ravel()


def sequence_feature(tokens,mode,*,permutation=None):
    """64 numeric coordinates or explicit None; no token/target IDs."""
    x=_token_views(tokens)
    if mode not in _MODES:raise ValueError("known representation mode")
    if mode.endswith("_shuffled"):
        p=np.asarray(permutation)
        if p.shape!=(len(x),) or p.dtype.kind not in "iu" or not np.array_equal(np.sort(p),np.arange(len(x))):
            raise ValueError("explicit exact order-shuffle control required")
        x=x[p]
    elif permutation is not None:
        raise ValueError("permutation is only an explicit shuffle control")
    if mode=="stock_analog":
        # Equal lexical weights with stock positional factor; this is the
        # pre-temporal analogue for controlled opaque content tokens, not the
        # full Flat BPE/chemistry/stimulus path.
        v=(x*(1.+.15*np.arange(len(x))/len(x))[:,None]).sum(0)
        n=float(np.linalg.norm(v));value=v/n if n>1e-12 else None
    elif mode=="bag":
        s=np.maximum(_cos(x)[np.triu_indices(len(x),1)],0.)**4
        value=np.quantile(s,np.linspace(0,1,D))
    elif mode.startswith("ordered"):
        value=_ordered(x)
    else:
        value=_topology(x)
    if value is not None and mode.endswith("_recode"):value=value.take(_RECODE)
    return None if value is None else tuple(float(t) for t in value)


def _text(x):
    if type(x) is not str or not x or len(x)>256:
        raise ValueError("bounded opaque identifier required")
    return x


@dataclass(frozen=True)
class Example:
    """Externally declared source group, raw source digest and optional type."""
    group: str
    source_sha: str
    view: tuple | None
    type_id: str | None

    def __post_init__(self):
        _text(self.group)
        if type(self.source_sha) is not str or len(self.source_sha)!=64 or any(c not in "0123456789abcdef" for c in self.source_sha):
            raise ValueError("source SHA256 required")
        if self.type_id is not None:_text(self.type_id)
        if self.view is not None:
            v=np.asarray(self.view,dtype=float)
            if v.shape!=(D,) or not np.isfinite(v).all() or np.max(np.abs(v))>1e6:
                raise ValueError("bounded finite 64D feature required")
            object.__setattr__(self,"view",tuple(map(float,v)))


@dataclass(frozen=True)
class Candidate:
    status: str
    type_id: str | None
    nearest: str | None
    distance: float | None
    margin: float | None
    authority: str = "candidate_only"


@dataclass(frozen=True)
class Model:
    labels: tuple
    centers: tuple
    radius: float | None
    margin: float | None
    cal_groups: int
    cal_unknown_groups: int
    cal_coverage: float

    def __post_init__(self):
        if type(self.labels) is not tuple or not 2<=len(self.labels)<=64 or len(set(self.labels))!=len(self.labels):
            raise ValueError("bounded unique type inventory")
        for label in self.labels:_text(label)
        a=np.asarray(self.centers,dtype=float)
        if a.shape!=(len(self.labels),D) or not np.isfinite(a).all() or np.max(np.abs(a))>1e6:
            raise ValueError("bounded finite center matrix")
        object.__setattr__(self,"centers",tuple(tuple(map(float,row)) for row in a))
        if (self.radius is None)!=(self.margin is None) or (
            self.radius is not None and (not math.isfinite(self.radius) or self.radius<0
                                        or not math.isfinite(self.margin) or self.margin<0)):
            raise ValueError("calibrated or disabled thresholds")
        if (type(self.cal_groups) is not int or self.cal_groups<8
                or type(self.cal_unknown_groups) is not int or self.cal_unknown_groups<8
                or not math.isfinite(self.cal_coverage) or not 0<=self.cal_coverage<=1):
            raise ValueError("valid empirical calibration inventory")

    def predict(self,view):
        if view is None:
            return Candidate("unknown",None,None,None,None)
        v=np.asarray(view,dtype=float)
        if v.shape!=(D,) or not np.isfinite(v).all() or np.max(np.abs(v))>1e6:
            raise ValueError("bounded finite 64D feature required")
        d=np.linalg.norm(np.asarray(self.centers)-v,axis=1)
        ix=np.argsort(d,kind="stable")
        nearest=self.labels[int(ix[0])];distance=float(d[ix[0]])
        margin=float(d[ix[1]]-d[ix[0]])
        ok=(self.radius is not None and self.margin is not None
            and distance<=self.radius+1e-12 and margin>=max(self.margin,1e-10)-1e-12)
        return Candidate("candidate" if ok else "unknown",nearest if ok else None,
                         nearest,distance,margin)


def fit(fit_rows,cal_rows):
    """Independent group fit and conservative empirical calibration.

    Fixed radius/margin grid from correctly ranked calibration examples.
    Require >=80% group-balanced positive coverage and zero wrong or unknown
    admissions in calibration. If impossible, remain entirely unknown.
    Thresholds are empirical, not a population-confidence guarantee.
    """
    rows=(fit_rows,cal_rows)
    if any(type(part) not in (tuple,list) or not 1<=len(part)<=8192 for part in rows):
        raise ValueError("bounded fit/cal sequences required")
    train,cal=map(tuple,rows)
    if any(type(r) is not Example for r in train+cal):
        raise TypeError("typed observed examples required")
    if set(r.group for r in train)&set(r.group for r in cal) or len({r.source_sha for r in train+cal})!=len(train+cal):
        raise ValueError("duplicate or group-overlapping evidence")
    if any(r.type_id is None for r in train):
        raise ValueError("fit requires declared observed types")
    labels=tuple(sorted({r.type_id for r in train}))
    if not 2<=len(labels)<=64 or any(r.type_id not in labels and r.type_id is not None for r in cal):
        raise ValueError("finite declared type inventory required")
    means=[]
    for label in labels:
        subset=[r for r in train if r.type_id==label and r.view is not None]
        groups=sorted({r.group for r in subset})
        if len(groups)<8:raise ValueError("minimum eight independent fit groups per type")
        means.append(tuple(np.mean([np.mean([r.view for r in subset if r.group==g],axis=0)
                                   for g in groups],axis=0)))
    cal_groups={r.group for r in cal if r.type_id is not None}
    unknown_groups={r.group for r in cal if r.type_id is None}
    if len(cal_groups)<8 or len(unknown_groups)<8:
        raise ValueError("minimum eight positive and unknown calibration groups")
    if any(len({r.group for r in cal if r.type_id==l})<8 for l in labels):
        raise ValueError("minimum eight calibration groups per declared type")
    base=Model(labels,tuple(means),None,None,len(cal_groups),len(unknown_groups),0.)
    diag=[base.predict(r.view) for r in cal]
    # Group-balanced denominator includes all known rows (including absent views).
    group_n={g:sum(r.group==g and r.type_id is not None for r in cal) for g in cal_groups}
    good=[i for i,(r,q) in enumerate(zip(cal,diag)) if r.type_id is not None and q.nearest==r.type_id]
    if not good:return base
    radii=np.quantile([diag[i].distance for i in good],[.8,.9,.95,1.])
    margins=np.quantile([diag[i].margin for i in good],[0.,.05,.10,.25])
    best=None
    for radius in radii:
        for margin in margins:
            ok=[q.distance is not None and q.distance<=radius+1e-12 and q.margin>=max(margin,1e-10)-1e-12 for q in diag]
            if any(a and (r.type_id is None or q.nearest!=r.type_id) for a,r,q in zip(ok,cal,diag)):continue
            coverage=sum(1./group_n[r.group] for a,r in zip(ok,cal) if a)/len(cal_groups)
            if coverage+1e-12<.8:continue
            candidate=(-round(coverage,12),float(radius),-float(margin))
            if best is None or candidate<best:best=candidate
    return base if best is None else Model(labels,tuple(means),best[1],-best[2],
                                  len(cal_groups),len(unknown_groups),-best[0])


def assess(model,rows):
    """Held evaluation only; labels never passed to predict."""
    result=dict(known=0,unknown=0,correct=0,wrong=0,refused_known=0,
                accepted_unknown=0,refused_unknown=0,raw_nearest_correct=0)
    for r in rows:
        q=model.predict(r.view)
        if r.type_id is None:
            result["unknown"]+=1
            result["accepted_unknown" if q.status=="candidate" else "refused_unknown"]+=1
        else:
            result["known"]+=1
            result["raw_nearest_correct"]+=int(q.nearest==r.type_id)
            key="refused_known" if q.status=="unknown" else ("correct" if q.type_id==r.type_id else "wrong")
            result[key]+=1
    return result
