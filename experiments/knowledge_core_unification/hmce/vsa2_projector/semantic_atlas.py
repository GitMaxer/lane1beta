"""Experimental, versioned semantic charts over a fixed 64D observation space.

An evolving catalog is explicit state M, not a new factual ledger. Chart IDs
are allocated, never decoded from meaning or reused. A chart revision is an
invertible coordinate map plus independently calibrated routing support.
All routes and relation completions are candidates, not facts or write grants.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from hashlib import sha256
import json
import math
import numpy as np

from ..schema import LABELS
from .metric_geometry import screening_sq

D = 64
ANCHOR_SCHEMA_SHA=sha256("\n".join(LABELS).encode()).hexdigest()
assert len(LABELS)==D
VERSION = "vsa2.semantic-atlas.v1"


def _dump(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha(o):
    return sha256(_dump(o).encode()).hexdigest()


def _text(x):
    if type(x) is not str or not x.strip() or len(x) > 1024:
        raise ValueError("nonempty bounded text required")
    return x


def _vec(x):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != (D,) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1e9:
        raise ValueError("bounded finite 64D observation required")
    return tuple(map(float, a))


def _mat(x):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != (D, D) or not np.isfinite(a).all():
        raise ValueError("finite 64x64 matrix required")
    return tuple(tuple(map(float, r)) for r in a)


def _orthogonal(x):
    a = np.asarray(_mat(x))
    if not np.allclose(a.T @ a, np.eye(D), atol=1e-8, rtol=0):
        raise ValueError("expected invertible orthogonal basis")
    return _mat(a)


class Refused(ValueError):
    """No mutation performed: evidence or geometric gate did not qualify."""


@dataclass(frozen=True, order=True)
class Ref:
    space: int
    version: int

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.space, self.version)):
            raise ValueError("positive numeric space ID and revision required")


@dataclass(frozen=True)
class Observation:
    group: str
    receipt: str
    context: str
    point: tuple
    origin: str = "observed"

    def __post_init__(self):
        for x in (self.group, self.receipt, self.context):
            _text(x)
        if self.origin not in ("observed", "inferred"):
            raise ValueError("explicit origin")
        object.__setattr__(self, "point", _vec(self.point))


@dataclass(frozen=True)
class Pair:
    group: str
    receipt: str
    context: str
    before: tuple
    after: tuple
    origin: str = "observed"

    def __post_init__(self):
        for x in (self.group, self.receipt, self.context):
            _text(x)
        if self.origin not in ("observed", "inferred"):
            raise ValueError("explicit origin")
        object.__setattr__(self, "before", _vec(self.before))
        object.__setattr__(self, "after", _vec(self.after))


@dataclass(frozen=True)
class Policy:
    min_fit: int = 24
    min_cal: int = 12
    min_negative: int = 12
    covariance_ridge: float = .25
    radius_factors: tuple = (1., 1.25, 1.5, 2.)
    coverage: float = .90
    false_accept: float = .05
    novelty: float = .90
    continuity: float = .80
    split_gain: float = .55
    split_separation: float = 2.
    ambiguity: float = .10
    max_exact: int = 32
    min_pair_fit: int = 80
    max_pair_error: float = .12

    def __post_init__(self):
        if any(type(k) is not int or k < 2 for k in (self.min_fit,self.min_cal,self.min_negative)) or type(self.min_pair_fit) is not int or self.min_pair_fit <= D or type(self.max_exact) is not int or self.max_exact<1:
            raise ValueError("insufficient independent group limits")
        if not all(math.isfinite(x) and 0 < x <= 1 for x in (self.coverage,self.novelty,self.continuity,self.split_gain,self.max_pair_error)):
            raise ValueError("invalid policy fractions")
        if not (0 <= self.false_accept < 1 and 0 <= self.ambiguity < 1 and
                self.covariance_ridge > 0 and math.isfinite(self.covariance_ridge) and
                self.split_separation > 0 and math.isfinite(self.split_separation)):
            raise ValueError("invalid geometry policy")
        if not self.radius_factors or any(not math.isfinite(x) or x <= 0 for x in self.radius_factors):
            raise ValueError("invalid radius grid")
        object.__setattr__(self,"radius_factors",tuple(self.radius_factors))


def _batch(parts, context, mins, cls=Observation):
    """One explicit independent group per sample; caller asserts independence."""
    parts = tuple(tuple(p) for p in parts)
    seen_g, seen_r, seen_features = set(), set(), set()
    for part, minimum in zip(parts,mins):
        if len(part)<minimum:
            raise Refused("insufficient independent groups")
        features=set()
        for p in part:
            if type(p) is not cls or p.context!=context or p.origin!="observed":
                raise Refused("only scope-matched observed receipts qualify")
            if p.group in seen_g or p.receipt in seen_r:
                raise Refused("duplicate witness/group or fit/calibration overlap")
            seen_g.add(p.group); seen_r.add(p.receipt)
            features.add(_sha(p.point if cls is Observation else p.before))
        if features.intersection(seen_features):
            raise Refused("identical feature observation across partitions")
        seen_features.update(features)
    return parts


def _groups(seq):
    return tuple(sorted(_sha(p.group) for p in seq))


def _evidence(seq):
    return _sha([asdict(p) for p in sorted(seq,key=lambda p:p.group)])


def _points(seq):
    return np.asarray([p.point for p in seq],dtype=float)


@dataclass(frozen=True)
class Chart:
    ref: Ref
    predecessor: Ref | None  # revision predecessor or parent of a split
    context: str
    anchors: tuple
    center: tuple
    basis: tuple
    scale: tuple
    radius: float
    fit_n: int
    cal_n: int
    reject_n: int
    cal_covered: int
    cal_false: int
    groups: tuple
    evidence_sha: str

    def __post_init__(self):
        _text(self.context)
        if len(set(self.anchors))!=len(self.anchors) or any(type(a) is not int or not 0<=a<D for a in self.anchors):
            raise ValueError("anchors refer to initial 64D schema only")
        object.__setattr__(self,"anchors",tuple(self.anchors))
        object.__setattr__(self,"center",_vec(self.center))
        object.__setattr__(self,"basis",_orthogonal(self.basis))
        object.__setattr__(self,"scale",_vec(self.scale))
        if min(self.scale)<=0 or not math.isfinite(self.radius) or self.radius<=0:
            raise ValueError("strictly positive scale and radius")
        if not (self.fit_n>=2 and self.cal_n>=2 and self.reject_n>=2 and
                0<=self.cal_covered<=self.cal_n and 0<=self.cal_false<=self.reject_n):
            raise ValueError("invalid calibration counts")
        object.__setattr__(self,"groups",tuple(self.groups))
        if len(set(self.groups))!=self.fit_n+self.cal_n+self.reject_n:
            raise ValueError("group-count mismatch")
        if len(self.evidence_sha)!=64:
            raise ValueError("missing evidence digest")

    def encode(self, point):
        return _vec((np.asarray(_vec(point))-self.center) @ np.asarray(self.basis) / self.scale)

    def decode(self, coords):
        return _vec((np.asarray(_vec(coords))*self.scale) @ np.asarray(self.basis).T + self.center)

    def score(self, point):
        return float(np.linalg.norm(self.encode(point))/math.sqrt(D)/self.radius)

    def metric_distance(self, a, b):
        """Version-specific learned local metric in original observation units."""
        return float(np.linalg.norm((np.asarray(_vec(a))-np.asarray(_vec(b))) @ np.asarray(self.basis) / self.scale))

    def support(self):
        return {"coverage":self.cal_covered/self.cal_n,"false_accept":self.cal_false/self.reject_n,
                "positive_groups":self.cal_n,"negative_groups":self.reject_n}


def _fit_chart(ref, parent, context, anchors, fit, cal, reject, p):
    fit,cal,reject=_batch((fit,cal,reject),context,(p.min_fit,p.min_cal,p.min_negative))
    x=_points(fit)
    mean=x.mean(axis=0)
    z=x-mean
    cov=z.T@z/len(x)
    ev,basis=np.linalg.eigh(cov)
    floor=max(float(np.trace(cov)/D)*p.covariance_ridge,1e-10)
    scale=np.sqrt(np.maximum(ev,0)+floor)
    def distance(rows):
        return np.linalg.norm((_points(rows)-mean)@basis/scale,axis=1)/math.sqrt(D)
    fd,cd,rd=(distance(a) for a in (fit,cal,reject))
    base=max(float(np.quantile(fd,.95)),1e-8)
    options=[]
    for f in p.radius_factors:
        r=base*f
        covered=int(np.sum(cd<=r)); false=int(np.sum(rd<=r))
        if covered/len(cal)>=p.coverage and false/len(reject)<=p.false_accept:
            options.append((-covered,false,r,covered))
    if not options:
        raise Refused("no independently calibrated chart radius")
    _,false,r,covered=min(options)
    all_rows=fit+cal+reject
    return Chart(ref,parent,context,tuple(anchors),_vec(mean),_mat(basis),_vec(scale),r,
                 len(fit),len(cal),len(reject),covered,false,_groups(all_rows),_evidence(all_rows))


@dataclass(frozen=True)
class Address:
    """Immutable address to original chart. Not an HKB fact or observation grant."""
    namespace: str
    chart: Ref
    coords: tuple
    group: str
    receipt: str

    def __post_init__(self):
        _text(self.namespace); _text(self.group); _text(self.receipt)
        object.__setattr__(self,"coords",_vec(self.coords))


@dataclass(frozen=True)
class Transport:
    original: Address
    target: Ref
    coords: tuple
    reconstruction_error: float
    authority: str = "candidate_coordinates_only"


@dataclass(frozen=True)
class Candidate:
    chart: Ref
    coords: tuple
    relative_radius: float
    calibration: tuple  # empirical coverage, false accept, group counts
    relation_ids: tuple  # immutable links visible at the time of routing


@dataclass(frozen=True)
class Route:
    namespace: str
    context: str
    status: str
    candidates: tuple
    total_in_support: int | None
    coarse_rejected: int = 0
    exact_evaluated: int = 0
    unexamined: int = 0


@dataclass(frozen=True)
class Link:
    id: int
    source: Ref
    role: str
    mean_x: tuple
    mean_y: tuple
    rotation: tuple
    residual: float
    cal_n: int
    groups: tuple
    evidence_sha: str
    inherited_from: int | None = None

    def __post_init__(self):
        if type(self.id) is not int or self.id<1 or self.cal_n<2 or not (math.isfinite(self.residual) and self.residual>=0):
            raise ValueError("invalid link")
        _text(self.role)
        object.__setattr__(self,"mean_x",_vec(self.mean_x))
        object.__setattr__(self,"mean_y",_vec(self.mean_y))
        object.__setattr__(self,"rotation",_orthogonal(self.rotation))
        object.__setattr__(self,"groups",tuple(self.groups))
        if len(set(self.groups))!=len(self.groups) or len(self.groups)<self.cal_n or len(self.evidence_sha)!=64:
            raise ValueError("link provenance missing")

    def apply(self, x):
        return _vec((np.asarray(_vec(x))-self.mean_x)@np.asarray(self.rotation)+self.mean_y)


def _pair_error(link, pairs):
    y=np.asarray([p.after for p in pairs])
    pred=np.asarray([link.apply(p.before) for p in pairs])
    # Normalize by centered target spread, not by arbitrary translation.
    denom=max(float(np.sqrt(np.mean(np.sum((y-y.mean(0))**2,axis=1)))),1e-12)
    return float(np.sqrt(np.mean(np.sum((pred-y)**2,axis=1)))/denom)


def _clusters(x):
    """Deterministic bisecting 2-means, no labels supplied."""
    a=x[np.argmax(np.sum((x-x.mean(0))**2,axis=1))]
    b=x[np.argmax(np.sum((x-a)**2,axis=1))]
    centers=np.stack((a,b))
    labels=None
    for _ in range(50):
        new=np.argmin(np.sum((x[:,None,:]-centers[None,:,:])**2,axis=2),axis=1)
        if len(set(new))<2:
            raise Refused("degenerate split")
        if labels is not None and np.array_equal(new,labels):
            break
        labels=new
        centers=np.stack([x[labels==k].mean(axis=0) for k in (0,1)])
    return centers,labels


class Catalog:
    """Append-only chart/link records, mutable routing heads; no native side effects."""
    def __init__(self, namespace, policy=Policy()):
        self.namespace=_text(namespace)
        self.policy=policy
        self._charts={}
        self._active={}
        self._links={}
        self._next_space=1
        self._next_link=1
        self._derived={}  # read-only numerical cache; not part of M or snapshot
        self._coarse_cache={}

    def _geometry(self, ref):
        if ref not in self._derived:
            c=self.chart(ref)
            center=np.asarray(c.center); projection=np.asarray(c.basis)/np.asarray(c.scale)
            center.setflags(write=False); projection.setflags(write=False)
            extent=math.sqrt(D)*c.radius*max(c.scale)
            self._derived[ref]=(center,projection,extent)
        return self._derived[ref]

    def _inside(self, ref, point):
        center,projection,extent=self._geometry(ref)
        delta=np.asarray(point)-center
        if np.linalg.norm(delta)>extent*(1+1e-12):
            return False
        return float(np.linalg.norm(delta@projection))/math.sqrt(D)<=self.chart(ref).radius

    def chart(self, ref):
        return self._charts[ref]

    def link(self, id):
        return self._links[id]

    def active(self):
        return tuple(sorted(self._active.values()))

    def _active_chart(self, ref):
        if self._active.get(ref.space)!=ref:
            raise Refused("only current routing head may evolve")
        return self.chart(ref)

    def _fresh_cal(self, ref, cal):
        prev=set()
        current=ref
        while current is not None:
            c=self.chart(current)
            prev.update(c.groups)
            current=c.predecessor
        if prev.intersection(_groups(cal)):
            raise Refused("calibration must be fresh along lineage")

    def birth(self, context, fit, cal, reject, *, anchors=()):
        """No automatic discovery from inferred events; explicit observations only."""
        fit,cal,reject=_batch((fit,cal,reject),context,
                              (self.policy.min_fit,self.policy.min_cal,self.policy.min_negative))
        ref=Ref(self._next_space,1)
        old=[self.chart(r) for r in self.active() if self.chart(r).context==context]
        if old:
            novel=sum(not any(self._inside(c.ref,p.point) for c in old) for p in cal)/len(cal)
            if novel<self.policy.novelty:
                raise Refused("new chart overlaps existing calibrated support")
            if set(_groups(cal)).intersection(g for c in old for g in c.groups):
                raise Refused("birth calibration reused existing groups")
        c=_fit_chart(ref,None,context,anchors,fit,cal,reject,self.policy)
        self._charts[ref]=c; self._active[ref.space]=ref; self._next_space+=1
        return ref

    def refine(self, ref, fit, cal, reject, *, protected=()):
        old=self._active_chart(ref)
        fit,cal,reject=_batch((fit,cal,reject),old.context,
                              (self.policy.min_fit,self.policy.min_cal,self.policy.min_negative))
        self._fresh_cal(ref,cal+reject)
        if not set(_groups(fit))-set(old.groups):
            raise Refused("new fit evidence required")
        if np.mean([old.score(a.point)<=1 for a in cal])<self.policy.continuity:
            raise Refused("revision loses semantic overlap; consider birth/split")
        new=Ref(ref.space,ref.version+1)
        c=_fit_chart(new,ref,old.context,old.anchors,fit,cal,reject,self.policy)
        protected=tuple(protected)
        if protected:
            _batch((fit,cal,reject,protected),old.context,
                   (self.policy.min_fit,self.policy.min_cal,self.policy.min_negative,1))
            if any(old.score(a.point)>1 or c.score(a.point)>1 for a in protected):
                raise Refused("protected observed cue would lose active support")
        self._charts[new]=c; self._active[ref.space]=new
        return new

    def split(self, ref, fit, cal, reject):
        """Held distortion/separation gate, then two independently gated charts.
        No implicit reassignment of old addresses or inheritance of factual roles.
        """
        old=self._active_chart(ref)
        p=self.policy
        fit,cal,reject=_batch((fit,cal,reject),old.context,(2*p.min_fit,2*p.min_cal,p.min_negative))
        self._fresh_cal(ref,cal+reject)
        if not set(_groups(fit))-set(old.groups):
            raise Refused("new fit evidence required")
        # A split is a refinement of this space, not a birth outside support.
        if np.mean([old.score(a.point)<=1 for a in fit+cal])<p.coverage:
            raise Refused("split samples lack parent support")
        x,y=_points(fit),_points(cal)
        centers,a=_clusters(x)
        b=np.argmin(np.sum((y[:,None,:]-centers[None,:,:])**2,axis=2),axis=1)
        within=float(np.mean(np.sum((x-centers[a])**2,axis=1)))
        separation=float(np.linalg.norm(centers[0]-centers[1])/max(math.sqrt(within),1e-12))
        pooled=float(np.mean(np.sum((y-x.mean(0))**2,axis=1)))
        child=float(np.mean(np.sum((y-centers[b])**2,axis=1)))
        gain=1-child/max(pooled,1e-12)
        if gain<p.split_gain or separation<p.split_separation:
            raise Refused("insufficient held split gain/separation")
        refs=tuple(Ref(self._next_space+k,1) for k in (0,1))
        charts=[]
        for k,r in enumerate(refs):
            f=tuple(v for v,j in zip(fit,a) if j==k)
            c=tuple(v for v,j in zip(cal,b) if j==k)
            n=tuple(v for v,j in zip(cal,b) if j!=k)+reject
            charts.append(_fit_chart(r,ref,old.context,old.anchors,f,c,n,p))
        # Neither child alone may admit the other's known calibration points.
        # All checks finish before allocating or retiring a head.
        del self._active[ref.space]
        for c in charts:
            self._charts[c.ref]=c; self._active[c.ref.space]=c.ref
        self._next_space+=2
        return refs,{"held_distortion_gain":gain,"fit_separation":separation,
                     "held_cluster_counts":[int(np.sum(b==k)) for k in (0,1)]}

    def route(self, point, context, *, budget=2):
        point=_vec(point); _text(context)
        if type(budget) is not int or not 1<=budget<=4:
            raise ValueError("fixed bounded routing budget 1..4")
        candidates=[]; possible=[]; coarse_rejected=0
        # The circumscribed sphere is a necessary condition for the ellipsoid.
        # It never drops an in-support point except for numerical roundoff,
        # covered by the explicit relative tolerance. Coarse scan is O(KD).
        refs=tuple(r for r in self.active() if self.chart(r).context==context)
        if refs:
            cache=self._coarse_cache.get(context)
            if cache is None or cache[0]!=refs:
                geom=tuple(self._geometry(r) for r in refs)
                centers=np.stack([g[0] for g in geom]); limits=np.array([g[2]*(1+1e-12) for g in geom])
                centers.setflags(write=False); limits.setflags(write=False)
                cache=(refs,centers,limits)
                self._coarse_cache[context]=cache
            _,centers,limits=cache
            deltas=np.asarray(point)-centers
            rejected=screening_sq(deltas,limits)
            coarse_rejected=int(rejected.sum())
            indices=np.flatnonzero(~rejected)
            # Do not evaluate dense metrics when the fixed exact budget is exceeded.
            if len(indices)>self.policy.max_exact:
                return Route(self.namespace,context,"compute_budget_exhausted",(),None,coarse_rejected,0,len(indices))
            possible=[(refs[i],deltas[i],self._geometry(refs[i])[1]) for i in indices]
        if len(possible)>self.policy.max_exact:
            return Route(self.namespace,context,"compute_budget_exhausted",(),None,coarse_rejected,0,len(possible))
        for r,delta,projection in possible:
            c=self.chart(r); coords=_vec(delta@projection)
            score=float(np.linalg.norm(coords))/math.sqrt(D)/c.radius
            if score<=1:
                s=c.support()
                candidates.append(Candidate(r,coords,score,
                    (s["coverage"],s["false_accept"],s["positive_groups"],s["negative_groups"]),
                    tuple(l.id for l in self._links.values() if l.source==r)))
        candidates.sort(key=lambda c:(c.relative_radius,c.chart))
        status="unknown" if not candidates else "routed"
        if len(candidates)>1 and candidates[1].relative_radius-candidates[0].relative_radius<=self.policy.ambiguity:
            status="ambiguous"
        return Route(self.namespace,context,status,tuple(candidates[:budget]),len(candidates),coarse_rejected,len(possible),0)

    def pin(self, ref, observation):
        c=self.chart(ref)
        if type(observation) is not Observation or observation.origin!="observed" or observation.context!=c.context:
            raise Refused("external observed receipt required; no inferred write")
        if c.score(observation.point)>1:
            raise Refused("outside chart support")
        return Address(self.namespace,ref,c.encode(observation.point),observation.group,observation.receipt)

    def resolve(self, address):
        if type(address) is not Address or address.namespace!=self.namespace:
            raise ValueError("foreign catalog address")
        return self.chart(address.chart).decode(address.coords)

    def _descends(self, ref, ancestor):
        while ref is not None:
            if ref==ancestor: return True
            ref=self.chart(ref).predecessor
        return False

    def transport(self, address, target):
        original=self.resolve(address); c=self.chart(target)
        if not self._descends(target,address.chart):
            raise Refused("explicit descendant revision required")
        if c.score(original)>1:
            raise Refused("outside descendant support; original retained")
        coords=c.encode(original)
        error=float(np.linalg.norm(np.asarray(c.decode(coords))-original))
        return Transport(address,target,coords,error)

    def _check_link_slot(self, ref, role):
        self._active_chart(ref); _text(role)
        if any(l.source==ref and l.role==role for l in self._links.values()):
            raise Refused("existing link immutable; evolve chart revision")

    def _link_support(self, ref, pairs):
        c=self.chart(ref)
        if np.mean([c.score(p.before)<=1 for p in pairs])<self.policy.coverage:
            raise Refused("pair input lacks source chart support")

    def learn_link(self, ref, role, fit, cal):
        self._check_link_slot(ref,role); c=self.chart(ref); p=self.policy
        fit,cal=_batch((fit,cal),c.context,(p.min_pair_fit,p.min_cal),Pair)
        self._fresh_cal(ref,cal)
        self._link_support(ref,fit+cal)
        x=np.asarray([a.before for a in fit]); y=np.asarray([a.after for a in fit])
        mx=x.mean(0); my=y.mean(0); xc=x-mx; yc=y-my
        if np.linalg.matrix_rank(xc)<D or np.linalg.matrix_rank(yc)<D:
            raise Refused("insufficient full-dimensional pair span")
        u,_,v=np.linalg.svd(xc.T@yc,full_matrices=False)
        l=Link(self._next_link,ref,role,_vec(mx),_vec(my),_mat(u@v),0.,len(cal),
               _groups(fit+cal),_evidence(fit+cal))
        error=_pair_error(l,cal)
        if error>p.max_pair_error:
            raise Refused("held relation residual exceeds gate")
        l=replace(l,residual=error)
        self._links[l.id]=l; self._next_link+=1
        return l.id

    def carry_link(self, link_id, target, cal):
        """Requalify unchanged operator on a descendant, never automatic inheritance."""
        old=self.link(link_id); self._check_link_slot(target,old.role)
        if not self._descends(target,old.source):
            raise Refused("link transfer outside lineage")
        c=self.chart(target)
        (cal,)=_batch((cal,),c.context,(self.policy.min_cal,),Pair)
        self._fresh_cal(target,cal)
        seen=set()
        ancestor=old
        while ancestor is not None:
            seen.update(ancestor.groups)
            ancestor=self.link(ancestor.inherited_from) if ancestor.inherited_from is not None else None
        if set(_groups(cal)).intersection(seen):
            raise Refused("link transfer calibration must be new")
        self._link_support(target,cal)
        l=Link(self._next_link,target,old.role,old.mean_x,old.mean_y,old.rotation,0.,
               len(cal),_groups(cal),_evidence(cal),old.id)
        error=_pair_error(l,cal)
        if error>self.policy.max_pair_error:
            raise Refused("unchanged link not supported by child evidence")
        l=replace(l,residual=error)
        self._links[l.id]=l; self._next_link+=1
        return l.id

    def infer_pinned(self, address, role):
        """Historical inference at the exact original chart revision, not rerouting."""
        point=self.resolve(address); _text(role)
        matches=[l for l in self._links.values() if l.source==address.chart and l.role==role]
        if len(matches)!=1:
            return {"status":"unqualified_link","authority":"inferred_only","point":None}
        l=matches[0]
        return {"status":"inferred","authority":"inferred_only","point":l.apply(point),
                "link":l.id,"source":asdict(address.chart),"held_residual":l.residual}

    def fork(self):
        """Stage a multi-operation update off-line in a single-writer catalog."""
        return self.restore(self.snapshot())

    def publish(self, draft, *, expected_digest, protected_reads=(), tolerance=1e-10):
        """Single-writer CAS guard: validate staged state and preserve old records.

        Optional, independently observed protected input/role-path pairs must
        retain ACTIVE inferred content and coverage within a fixed tolerance.
        Historical retention is mandatory regardless; active protection covers
        only audited cues. Not a concurrent lock or HKB write authority.
        """
        if self.digest()!=expected_digest:
            raise Refused("stale catalog publication")
        if type(draft) is not Catalog or draft.namespace!=self.namespace or draft.policy!=self.policy:
            raise Refused("foreign or incompatible draft")
        candidate=self.restore(draft.snapshot())
        if (any(candidate._charts.get(r)!=ch for r,ch in self._charts.items()) or
                any(candidate._links.get(i)!=l for i,l in self._links.items()) or
                candidate._next_space<self._next_space or candidate._next_link<self._next_link):
            raise Refused("historical state changed")
        if not math.isfinite(tolerance) or tolerance<0:
            raise ValueError("invalid protection tolerance")
        protected_reads=tuple(protected_reads)
        seen=set(); receipts=set()
        used={g for ch in candidate._charts.values() for g in ch.groups}
        used.update(g for l in candidate._links.values() for g in l.groups)
        for obs,roles in protected_reads:
            if (type(obs) is not Observation or obs.origin!="observed" or
                    obs.group in seen or obs.receipt in receipts or _sha(obs.group) in used):
                raise Refused("fresh independent observed protection receipt required")
            seen.add(obs.group); receipts.add(obs.receipt); roles=tuple(roles)
            before=self.infer(obs.point,obs.context,roles)
            after=candidate.infer(obs.point,obs.context,roles)
            if (before["status"]!="inferred" or after["status"]!="inferred" or
                    np.linalg.norm(np.asarray(before["point"])-after["point"])>tolerance):
                raise Refused("protected active read would change or abstain")
        self._charts,self._active,self._links=(candidate._charts,candidate._active,candidate._links)
        self._next_space,self._next_link=candidate._next_space,candidate._next_link
        self._derived={}
        self._coarse_cache={}
        return self.digest()

    def infer(self, point, context, roles):
        """Multi-step distributed transform; no target ID or target answer in cue.
        Intermediate routing is recomputed from predicted vector; fail closed.
        """
        point=_vec(point); roles=tuple(roles)
        if not roles or len(roles)>8:
            raise ValueError("bounded nonempty role path")
        trace=[]
        for role in roles:
            r=self.route(point,context)
            if r.status!="routed":
                return {"status":r.status,"authority":"inferred_only","point":None,"trace":trace}
            ref=r.candidates[0].chart
            matches=[l for l in self._links.values() if l.source==ref and l.role==role]
            if len(matches)!=1:
                return {"status":"unqualified_link","authority":"inferred_only","point":None,"trace":trace}
            l=matches[0]; point=l.apply(point)
            trace.append({"source":asdict(ref),"link":l.id,"role":role,"held_residual":l.residual})
        return {"status":"inferred","authority":"inferred_only","point":point,"trace":trace}

    def wire(self, route):
        """Sparse active chart addresses/coordinates + calibrated outgoing relation handles."""
        if route.namespace!=self.namespace: raise ValueError("foreign route")
        ans=[]
        for c in route.candidates:
            chart=self.chart(c.chart)
            ans.append({"space_id":c.chart.space,"geometry_version":c.chart.version,
                "coordinates64":list(c.coords),"anchors":list(chart.anchors),
                "relative_radius":c.relative_radius,
                "empirical_calibration":{"coverage":c.calibration[0],"false_accept":c.calibration[1],
                    "positive_groups":c.calibration[2],"negative_groups":c.calibration[3]},
                "relations":[{"role":self.link(i).role,"link_id":i,"held_residual":self.link(i).residual}
                    for i in c.relation_ids]})
        return {"version":VERSION,"anchor_schema_sha":ANCHOR_SCHEMA_SHA,"namespace":self.namespace,"context":route.context,
                "status":route.status,"authority":"candidate_only","active":ans,
                "in_support":route.total_in_support,"coarse_rejected":route.coarse_rejected,
                "exact_evaluated":route.exact_evaluated,"unexamined":route.unexamined}

    def snapshot(self):
        payload={"version":VERSION,"anchor_schema_sha":ANCHOR_SCHEMA_SHA,"namespace":self.namespace,"policy":asdict(self.policy),
            "charts":[asdict(self._charts[r]) for r in sorted(self._charts)],
            "active":[asdict(r) for r in self.active()],
            "links":[asdict(self._links[i]) for i in sorted(self._links)],
            "next_space":self._next_space,"next_link":self._next_link}
        return _dump({"payload":payload,"sha256":_sha(payload)})

    def digest(self):
        return sha256(self.snapshot().encode()).hexdigest()

    @classmethod
    def restore(cls, blob):
        doc=json.loads(blob); data=doc["payload"]
        if doc["sha256"]!=_sha(data) or data["version"]!=VERSION or data.get("anchor_schema_sha")!=ANCHOR_SCHEMA_SHA:
            raise ValueError("catalog checksum/version mismatch")
        c=cls(data["namespace"],Policy(**data["policy"]))
        for row in data["charts"]:
            row=dict(row); row["ref"]=Ref(**row["ref"])
            if row["predecessor"] is not None: row["predecessor"]=Ref(**row["predecessor"])
            chart=Chart(**row); r=chart.ref; parent=chart.predecessor
            if r in c._charts or (parent is not None and parent not in c._charts):
                raise ValueError("duplicate or dangling chart reference")
            if parent is not None and c.chart(parent).context!=chart.context:
                raise ValueError("cross-context lineage")
            if r.version>1 and parent!=Ref(r.space,r.version-1):
                raise ValueError("broken revision sequence")
            if r.version==1 and parent is not None and parent.space>=r.space:
                raise ValueError("invalid split lineage")
            c._charts[r]=chart
        spaces={r.space for r in c._charts}
        if sorted(spaces)!=list(range(1,data["next_space"])):
            raise ValueError("space ID allocation corrupted")
        for row in data["active"]:
            r=Ref(**row)
            if r not in c._charts or r.space in c._active or any(q.space==r.space and q.version>r.version for q in c._charts):
                raise ValueError("invalid active head")
            c._active[r.space]=r
        # A retired parent cannot be silently reactivated in the snapshot.
        split_parents={ch.predecessor.space for ch in c._charts.values()
                       if ch.ref.version==1 and ch.predecessor is not None}
        if set(c._active)!=spaces-split_parents:
            raise ValueError("active/retired topology mismatch")
        slots=set()
        for row in data["links"]:
            row=dict(row); row["source"]=Ref(**row["source"]); l=Link(**row)
            slot=(l.source,l.role)
            if (l.id in c._links or l.source not in c._charts or slot in slots or
                    (l.inherited_from is not None and l.inherited_from not in c._links)):
                raise ValueError("invalid link inventory")
            if l.inherited_from is not None:
                old=c.link(l.inherited_from)
                if (old.role!=l.role or not c._descends(l.source,old.source) or
                        (old.mean_x,old.mean_y,old.rotation)!=(l.mean_x,l.mean_y,l.rotation)):
                    raise ValueError("inherited link changed")
            c._links[l.id]=l; slots.add(slot)
        if sorted(c._links)!=list(range(1,data["next_link"])):
            raise ValueError("link ID allocation corrupted")
        c._next_space=data["next_space"]; c._next_link=data["next_link"]
        # Canonical roundtrip also rejects noncanonical/extra fields.
        if c.snapshot()!=_dump(doc):
            raise ValueError("noncanonical snapshot")
        return c
