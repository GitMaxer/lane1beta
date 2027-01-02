"""Bounded robust contextual overlap for the read-only GOA atlas.

Verified identity and HKB fact status do not imply that one rigid map fits
every context. The procedure can retain a stable overlap and identify fit
anchors for which the shared map is unsupported. It never labels these HKB
facts wrong, changes their sources or predicts through a known exception.
No graph search, native writes, or execution authority.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
from math import ceil, comb

import numpy as np

from ..hkb.contract import encode, require
from .cross_space import (Atlas, RigidMap, ProjectionBatch, ProjectedPoint,
                          _sha, _vec, align, extract)
from .exact_scope import owner_matches,exact_region_equal


@dataclass(frozen=True)
class FitResult:
    status: str
    members: tuple[int, ...] = ()
    matrix: tuple[tuple[float, ...], ...] = ()
    translation: tuple[float, ...] = ()
    residuals: tuple[float, ...] = ()
    hypotheses: int = 0
    solver_calls: int = 0
    pair_pruned: int = 0
    rank_refusals: int = 0
    refits: int = 0
    pair_table_bytes: int = 0
    execution_permitted: bool = field(default=False, init=False)


def _samples(n, d, budget, seed):
    """Same deterministic proposal budget for all numerical controls."""
    sample_size = d + 1
    total = comb(n, sample_size)
    # First proposal is the full fit set, a cheap no-exception path.
    yield tuple(range(n))
    if n == sample_size or budget <= 1:
        return
    if total <= budget-1:
        yield from combinations(range(n), sample_size)
        return
    rng = np.random.default_rng(seed)
    seen = set()
    for _ in range(16 * budget):
        sample = tuple(sorted(map(int, rng.choice(n, sample_size, replace=False))))
        if sample in seen:
            continue
        seen.add(sample)
        yield sample
        if len(seen) == budget-1:
            break


def _fit(x, y, kind, rank_ratio, ridge_fraction):
    xc, yc = x.mean(axis=0), y.mean(axis=0)
    a, b = x-xc, y-yc
    covariance = a.T @ b
    if kind == "rigid":
        u, s, vt = np.linalg.svd(covariance, full_matrices=False)
        if s[0] <= 1e-14 or s[-1] / s[0] < rank_ratio:
            return None
        r = u @ vt
    else:
        gram = a.T @ a
        singular = np.linalg.svd(gram, compute_uv=False)
        if singular[0] <= 1e-14 or singular[-1] / singular[0] < rank_ratio:
            return None
        if kind == "ols":
            r = np.linalg.lstsq(a, b, rcond=None)[0]
        else:
            regularization = ridge_fraction * float(np.trace(gram)/len(gram))
            r = np.linalg.solve(gram + regularization*np.eye(len(gram)), covariance)
    return r, yc-xc @ r


def _pair_table(x, y, tolerance):
    # For any orthogonal R and translation t, if the errors of BOTH points
    # are <= tolerance then | ||x_i-x_j|| - ||y_i-y_j|| | <= 2*tolerance.
    # This is a necessary, not sufficient, condition. No nearest-neighbour
    # graph/solver; only this local sample arithmetic. Precompute once for
    # the bounded FIT panel instead of repeating norm calculations for every
    # minimal hypothesis. The final bool table has exactly n*n bytes.
    i, j = np.triu_indices(len(x), 1)
    good=np.abs(np.linalg.norm(x[i]-x[j],axis=1)-
                np.linalg.norm(y[i]-y[j],axis=1)) <= 2*tolerance+1e-12
    table=np.eye(len(x),dtype=bool)
    table[i,j]=good
    table[j,i]=good
    return table


def fit_consensus(x, y, *, tolerance=.04, minimum_fraction=.65,
                  max_hypotheses=64, seed=311, rank_ratio=1e-4,
                  max_refits=3, kind="rigid", ridge_fraction=.01,
                  pair_bound=True):
    """FIT-only consensus selection, same d*d+d storage for every variant.

    A bounded sample set is considered; score by maximum number of points
    inside fixed tolerance, then minimum squared inlier error. Minimal
    samples must themselves be members of the consensus. The optional
    pair-distance necessary condition prunes only these eligible rigid
    samples and does not change the hypothesis space. The full-fit proposal
    is allowed to supply a rough initial mask. Final mask must be stable
    after bounded refits. Calibration and HKB are outside this numeric kernel.
    """
    x,y = np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    require(x.ndim==2 and y.shape==x.shape and np.isfinite(x).all()
            and np.isfinite(y).all() and 1 <= x.shape[1] < x.shape[0] <= 128,
            "bounded finite paired FIT rows")
    require(kind in ("rigid","ols","ridge") and type(pair_bound) is bool
            and isinstance(tolerance,(float,int)) and np.isfinite(tolerance) and tolerance > 0
            and isinstance(minimum_fraction,(int,float)) and .5 < minimum_fraction <= 1
            and type(max_hypotheses) is int and 1 <= max_hypotheses <= 4096
            and type(seed) is int and 0 <= seed < 1<<53
            and 0 < rank_ratio <= 1 and np.isfinite(rank_ratio)
            and type(max_refits) is int and 1 <= max_refits <= 8
            and isinstance(ridge_fraction,(int,float)) and 0 < ridge_fraction <= 1,
            "bounded consensus policy")
    n,d=x.shape
    minimum=max(d+1,ceil(n*minimum_fraction))
    best=None
    hypotheses=calls=pruned=rank_refusals=refits=0
    table=None
    for sample in _samples(n,d,max_hypotheses,seed):
        hypotheses+=1
        full=len(sample)==n
        ids=np.asarray(sample,dtype=np.intp)
        if kind=="rigid" and pair_bound and not full:
            if table is None:
                table=_pair_table(x,y,tolerance)
            if not np.all(table[ids[:,None],ids]):
                pruned+=1
                continue
        xa,ya=x[ids],y[ids]
        candidate=_fit(xa,ya,kind,rank_ratio,ridge_fraction)
        calls+=1
        if candidate is None:
            rank_refusals+=1
            continue
        r,t=candidate
        errors=np.linalg.norm(x@r+t-y,axis=1)
        members=tuple(map(int,np.flatnonzero(errors<=tolerance)))
        if len(members)<minimum or (not full and not set(sample)<=set(members)):
            continue
        cost=float(np.sum(errors[list(members)]**2))
        key=(-len(members),cost,sample)
        if best is None or key<best[0]:
            best=(key,members)
        # When all points are members, the final refit on the complete
        # input is identical regardless of which proposal supplied the mask.
        if len(members)==n:
            break
    if best is None:
        return FitResult("no_supported_consensus",hypotheses=hypotheses,
                         solver_calls=calls,pair_pruned=pruned,rank_refusals=rank_refusals,
                         pair_table_bytes=0 if table is None else table.nbytes)
    members=best[1]
    for _ in range(max_refits):
        refits+=1; calls+=1
        support=_fit(x[list(members)],y[list(members)],kind,rank_ratio,ridge_fraction)
        if support is None:
            rank_refusals+=1
            break
        r,t=support
        errors=np.linalg.norm(x@r+t-y,axis=1)
        new_members=tuple(map(int,np.flatnonzero(errors<=tolerance)))
        if new_members==members:
            return FitResult("candidate_only",members,tuple(_vec(a) for a in r),
                             _vec(t),_vec(errors),hypotheses,calls,pruned,
                             rank_refusals,refits,0 if table is None else table.nbytes)
        if len(new_members)<minimum:
            break
        members=new_members
    return FitResult("unstable_or_rank_deficient_consensus",hypotheses=hypotheses,
                     solver_calls=calls,pair_pruned=pruned,
                     rank_refusals=rank_refusals,refits=refits,
                     pair_table_bytes=0 if table is None else table.nbytes)


@dataclass(frozen=True)
class ConsensusMap:
    base: RigidMap
    all_fit_anchors: tuple[str,...]
    withheld_fit_anchors: tuple[str,...]
    tolerance: float
    minimum_fraction: float
    max_hypotheses: int
    seed: int
    rank_ratio: float
    max_refits: int
    pair_bound: bool
    fit_receipt: tuple[int,...]
    namespace: str
    execution_permitted: bool = field(default=False, init=False)

    @property
    def digest(self):
        return _sha(encode(dict(version="goa.consensus-map.v2",**asdict(self))))

    @property
    def map_bytes(self):
        return self.base.nbytes


@dataclass(frozen=True)
class ConsensusAlignment:
    status: str
    candidate: ConsensusMap | None
    fit: FitResult | None = None
    execution_permitted: bool = field(default=False, init=False)


def align_consensus(atlas, source, target, *, fit_anchors, validation_anchors,
                    tolerance=.04, calibration_tolerance=.05,
                    minimum_fraction=.65,max_hypotheses=64,seed=311,
                    rank_ratio=1e-4,max_refits=3,pair_bound=True):
    """Map a supported partial overlap; exceptions retain exact HKB facts.

    Validation set is never involved in consensus selection and is required
    independent of ALL requested fit anchors, including those withheld later.
    A validation exception denies the whole proposed map. No calibration
    trimming or held-target access.
    """
    require(type(atlas) is Atlas and source!=target, "distinct atlas regions")
    a,b=atlas.region(source),atlas.region(target)
    d=a.width
    require(d==b.width and a.spec.scope==b.spec.scope,
            "same scope/equal width")
    require(type(fit_anchors) is tuple and type(validation_anchors) is tuple
            and len(fit_anchors)==len(set(fit_anchors)) <= 128
            and len(validation_anchors)==len(set(validation_anchors))
            and not set(fit_anchors)&set(validation_anchors), "disjoint unique anchors")
    if len(fit_anchors)<d+1 or len(validation_anchors)<2:
        return ConsensusAlignment("insufficient_anchors",None)
    if not set(fit_anchors+validation_anchors)<=(
            {p.anchor for p in a.points}&{p.anchor for p in b.points}):
        return ConsensusAlignment("unverified_overlap",None)
    def groups(anchors):
        return {p[2] for k in anchors for r in (a,b) for p in r.point(k).pins}
    if groups(fit_anchors)&groups(validation_anchors):
        return ConsensusAlignment("nonindependent_validation_groups",None)
    x,y=(np.asarray([r.point(k).coordinate for k in fit_anchors]) for r in (a,b))
    fit=fit_consensus(x,y,tolerance=tolerance,minimum_fraction=minimum_fraction,
                      max_hypotheses=max_hypotheses,seed=seed,rank_ratio=rank_ratio,
                      max_refits=max_refits,pair_bound=pair_bound)
    if fit.status!="candidate_only":
        return ConsensusAlignment(fit.status,None,fit)
    selected=tuple(fit_anchors[i] for i in fit.members)
    withheld=tuple(k for k in fit_anchors if k not in selected)
    check=align(atlas,source,target,fit_anchors=selected,validation_anchors=validation_anchors,
                tolerance=calibration_tolerance,min_rank_ratio=rank_ratio)
    if check.candidate is None:
        return ConsensusAlignment(check.status,None,fit)
    # The independent exact base map must retain the FIT-only consensus.
    if check.candidate.rotation!=fit.matrix or check.candidate.translation!=fit.translation:
        return ConsensusAlignment("consensus_reconstruction_mismatch",None,fit)
    m=ConsensusMap(check.candidate,fit_anchors,withheld,float(tolerance),
                   float(minimum_fraction),max_hypotheses,seed,float(rank_ratio),
                   max_refits,pair_bound,(fit.hypotheses,fit.solver_calls,fit.pair_pruned,fit.rank_refusals,fit.refits,fit.pair_table_bytes),atlas.namespace)
    return ConsensusAlignment("candidate_only",m,fit)


def project_consensus_current(body,atlas,map_,anchors):
    """Current batch of inferred coordinates; known fit exceptions abstain."""
    require(type(atlas) is Atlas and type(map_) is ConsensusMap
            and type(anchors) is tuple and 0<len(anchors)<=4096
            and len(anchors)==len(set(anchors)), "bounded typed map projections")
    if not owner_matches(body,atlas)or getattr(map_,"namespace",None)!=atlas.namespace:
        return ProjectionBatch("foreign_owner_namespace")
    base=map_.base
    try:
        a,b=atlas.region(base.source),atlas.region(base.target)
    except KeyError:
        return ProjectionBatch("wrong_map_generation")
    if (a.digest,b.digest)!=(base.source_digest,base.target_digest):
        return ProjectionBatch("wrong_map_generation")
    fresh=extract(body,(a.spec,b.spec))
    if not (exact_region_equal(a,fresh.region(base.source))and exact_region_equal(b,fresh.region(base.target))):
        return ProjectionBatch("stale_hkb_regions",hkb_calls=fresh.hkb_calls,
                               hkb_inspected=fresh.hkb_inspected)
    check=align_consensus(atlas,base.source,base.target,
        fit_anchors=map_.all_fit_anchors,validation_anchors=base.validation_anchors,
        tolerance=map_.tolerance,calibration_tolerance=base.tolerance,
        minimum_fraction=map_.minimum_fraction,max_hypotheses=map_.max_hypotheses,
        seed=map_.seed,rank_ratio=map_.rank_ratio,max_refits=map_.max_refits,
        pair_bound=map_.pair_bound)
    if check.candidate is None or check.candidate.digest!=map_.digest:
        return ProjectionBatch("unqualified_transform",hkb_calls=fresh.hkb_calls,
                               hkb_inspected=fresh.hkb_inspected)
    dependencies=[r.point(k) for k in map_.all_fit_anchors+base.validation_anchors for r in (a,b)]
    shared_pins={p for d in dependencies for p in d.pins}
    shared_roles={role for d in dependencies for role in d.roles}
    ad,md=atlas.digest,map_.digest
    points=[]
    for k in anchors:
        try:
            point=a.point(k)
        except KeyError:
            points.append(ProjectedPoint("unverified_source_anchor",anchor=k))
            continue
        pins=tuple(sorted(shared_pins|set(point.pins)))
        roles=tuple(sorted(shared_roles|set(point.roles)))
        withheld=k in map_.withheld_fit_anchors
        points.append(ProjectedPoint("withheld_fit_exception" if withheld else "candidate_only",
                      point.identity,k,() if withheld else base.apply(point.coordinate),
                      pins,roles,ad,md,a.spec.labels,b.spec.labels))
    admitted=sum(p.status=="candidate_only" for p in points)
    status="candidate_only" if admitted==len(points) else "partially_admitted" if admitted else "no_admitted_anchors"
    return ProjectionBatch(status,tuple(points),fresh.hkb_calls,fresh.hkb_inspected)
