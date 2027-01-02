"""Readout-neutral temporary GOA geometry; no writes to HKB or native state.

Every coordinate is a tangent-space normal coordinate at the chart origin.
Curvatures are signed sectional curvatures; positive charts are conservatively
restricted to an open hemisphere, avoiding cut-locus/alias ambiguity.  Distances
are computed in the constant-curvature factors, not from ambient chord length.
Context weights define a metric only for a *fixed context*; comparing distances
under independently chosen contexts need not be symmetric or satisfy a triangle
inequality.  Models are detached, immutable and bound to caller evidence IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import math
import numpy as np


def _readonly(value: np.ndarray) -> np.ndarray:
    # Bytes-backed arrays cannot be made writable with setflags(write=True).
    value = np.asarray(value, dtype=np.float64)
    shape=value.shape
    return np.frombuffer(np.ascontiguousarray(value).tobytes(), dtype=np.float64).reshape(shape)


def _finite(value, name: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(value)):
        raise ValueError(f"nonfinite {name}")
    return value


@dataclass(frozen=True)
class ProductChart:
    dims: tuple[int, ...]
    curvatures: tuple[float, ...]

    def __post_init__(self):
        dims = tuple(self.dims)
        curvatures = tuple(float(k) for k in self.curvatures)
        if not dims or len(dims) != len(curvatures):
            raise ValueError("one curvature per nonempty factor")
        if any(isinstance(d, bool) or not isinstance(d, (int, np.integer)) or d < 1 for d in dims):
            raise ValueError("factor dimensions must be positive integers")
        if not all(math.isfinite(k) for k in curvatures):
            raise ValueError("curvatures must be finite")
        # Do not silently flatten subnormal k or accept chart scaling that loses
        # distinguishability.  The zero curvature case is an explicit geometry.
        if any(k != 0 and not 1e-12 <= abs(k) <= 1e12 for k in curvatures):
            raise ValueError("nonzero curvature outside supported float64 range [1e-12, 1e12]")
        object.__setattr__(self, "dims", tuple(int(d) for d in dims))
        object.__setattr__(self, "curvatures", curvatures)

    @property
    def width(self) -> int:
        return sum(self.dims)

    def blocks(self, point) -> tuple[np.ndarray, ...]:
        point = _finite(point, "chart coordinates")
        if point.ndim < 1 or point.shape[-1] != self.width:
            raise ValueError("coordinate width does not match chart")
        return tuple(np.split(point, np.cumsum(self.dims)[:-1], axis=-1))

    def validate(self, point) -> np.ndarray:
        point = _finite(point, "chart coordinates")
        for block, k in zip(self.blocks(point), self.curvatures):
            if k != 0:
                _radii(block, k)
        return point

    def squared_components(self, x, y) -> np.ndarray:
        """Broadcast leading dimensions and return one squared distance per factor."""
        x_blocks, y_blocks = self.blocks(x), self.blocks(y)
        return _finite(np.stack([_factor_d2(a, b, k) for a, b, k in zip(x_blocks, y_blocks, self.curvatures)], axis=-1), "squared factor distance")

    def prepare(self, coordinates, *, source_version: str) -> PreparedGeometry:
        """Prepare immutable radial fields for repeated exact reads in this chart."""
        return PreparedGeometry(self,coordinates,source_version=source_version)

    def interpolate(self, x, y, t: float) -> np.ndarray:
        """Exact shortest segment at t in [0,1] in each constant-curvature factor."""
        if not np.isscalar(t) or not math.isfinite(float(t)) or not 0 <= t <= 1:
            raise ValueError("interpolation fraction must be in [0,1]")
        x, y = np.broadcast_arrays(self.validate(x), self.validate(y))
        if t == 0:
            return x.copy()
        if t == 1:
            return y.copy()
        return np.concatenate([_interpolate(a, b, k, float(t)) for a, b, k in zip(self.blocks(x), self.blocks(y), self.curvatures)], axis=-1)


def _radii(x: np.ndarray, k: float) -> np.ndarray:
    radius = np.linalg.norm(np.ascontiguousarray(x), axis=-1, keepdims=True)
    if not np.all(np.isfinite(radius)):
        raise ValueError("coordinate norm overflow")
    if k != 0 and np.any((radius[...,0] < 1e-140) & np.any(x != 0,axis=-1)):
        raise ValueError("coordinate radius too small for stable curved geometry")
    if k > 0 and np.any(np.sqrt(k) * radius >= np.pi / 2):
        raise ValueError("positive-curvature coordinate outside open hemisphere")
    if k < 0 and np.any(np.sqrt(-k) * radius > 20.0):
        raise ValueError("negative-curvature coordinate exceeds stable chart radius")
    return radius


def _unit(x: np.ndarray, radius: np.ndarray) -> np.ndarray:
    return np.divide(x, radius, out=np.zeros_like(x), where=radius > 0)


def _no_collapse(distance2: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Distinct floating-point coordinates may be closer than squared-distance
    # precision allows. Refuse rather than returning a spurious identity.
    if np.any(distance2 == 0) and np.any((distance2 == 0) & np.any(x != y,axis=-1)):
        raise ValueError("distinct coordinates collapsed below float64 distance resolution")
    return distance2


def _half_distance_sq(x,y,rx,ry,sa,sb,k):
    s=np.sqrt(abs(k)); a=s*rx[...,0]; b=s*ry[...,0]
    # 1/2 (1-cos(theta)) = 1/4 ||u-v||², robust near identical directions.
    # Canonical row-major reduction avoids stride-dependent summation order
    # between a broadcast cue and a materialized prepared coordinate block.
    delta=_unit(x,rx)-_unit(y,ry)
    h=np.clip(np.sum(np.ascontiguousarray(delta*delta),axis=-1)/4,0,1)
    if k<0:
        dist=np.sinh((a-b)/2)**2+sa*sb*h
        d2=(2*np.arcsinh(np.sqrt(np.maximum(dist,0)))/s)**2
    else:
        dist=np.sin((a-b)/2)**2+sa*sb*h
        d2=(2*np.arcsin(np.sqrt(np.clip(dist,0,1)))/s)**2
    return _no_collapse(d2,x,y)


def _flat_d2(x,y):
    delta=x-y
    return _no_collapse(np.sum(np.ascontiguousarray(delta*delta),axis=-1),x,y)


def _factor_d2(x: np.ndarray, y: np.ndarray, k: float) -> np.ndarray:
    # Do not materialize a broadcast query to recompute its radius/trig n times.
    # The arithmetic below broadcasts only the final pairwise operations.
    if k == 0:
        return _flat_d2(x,y)
    rx, ry = _radii(x, k), _radii(y, k)
    s=np.sqrt(abs(k)); a=s*rx[...,0]; b=s*ry[...,0]
    sine=np.sin if k>0 else np.sinh
    return _half_distance_sq(x,y,rx,ry,sine(a),sine(b),k)


def _interpolate(x: np.ndarray, y: np.ndarray, k: float, t: float) -> np.ndarray:
    if k == 0:
        return (1-t)*x + t*y
    s = np.sqrt(abs(k))
    rx, ry = _radii(x, k), _radii(y, k)
    a, b = rx*s, ry*s
    sine = np.sin if k > 0 else np.sinh
    cosine = np.cos if k > 0 else np.cosh
    # Normalized ambient spatial coordinates.  Origin has no direction.
    u = sine(a)*_unit(x, rx)
    v = sine(b)*_unit(y, ry)
    theta = s*np.sqrt(_factor_d2(x, y, k))[..., None]
    denom = sine(theta)
    wa = np.divide(sine((1-t)*theta), denom, out=np.full_like(theta, 1-t), where=theta > 1e-8)
    wb = np.divide(sine(t*theta), denom, out=np.full_like(theta, t), where=theta > 1e-8)
    spatial = wa*u + wb*v
    time = wa*cosine(a) + wb*cosine(b)
    r = np.linalg.norm(spatial, axis=-1, keepdims=True)
    if k > 0:
        # atan2 avoids loss of precision near origin.
        angle = np.arctan2(r, time)
    else:
        angle = np.arcsinh(r)
    result = (angle / s) * _unit(spatial, r)
    _radii(result, k)
    return result


@dataclass(frozen=True, eq=False, init=False)
class PreparedGeometry:
    """Exact prepared coordinates for repeated reads; immutable, version-bound.

    For a flat factor only its coordinates are retained. For a curved factor
    retain its raw normal coordinates, radial coordinate, and sin/sinh of the
    scaled radius. This permits exactly the same distinct-coordinate collapse
    check as the direct kernel; raw data need not be duplicated outside cache.
    Caller must provide the current source identity; this does not authenticate
    HKB membership. Curved blocks cost exactly two extra float64 scalars per
    point relative to normal coordinates. No approximate dot kernel is used.
    """
    chart: ProductChart
    source_version: str
    _factors: tuple[tuple[np.ndarray, ...], ...]

    def __init__(self, chart: ProductChart, coordinates, *, source_version: str):
        if not isinstance(source_version,str) or not source_version.strip():
            raise ValueError("source version required")
        factors=[]
        for block,k in zip(chart.blocks(coordinates),chart.curvatures):
            if k == 0:
                factors.append((_readonly(block),)); continue
            radius=_radii(block,k)
            a=np.sqrt(abs(k))*radius[...,0]
            sine=np.sin(a) if k>0 else np.sinh(a)
            factors.append((_readonly(block),_readonly(radius),_readonly(sine)))
        object.__setattr__(self,"chart",chart)
        object.__setattr__(self,"source_version",source_version)
        object.__setattr__(self,"_factors",tuple(factors))

    @property
    def numeric_nbytes(self) -> int:
        return sum(a.nbytes for factor in self._factors for a in factor)

    def squared_components(self, other: PreparedGeometry, *, source_version: str) -> np.ndarray:
        if not isinstance(other,PreparedGeometry) or self.chart!=other.chart:
            raise ValueError("prepared chart mismatch")
        if source_version!=self.source_version or source_version!=other.source_version:
            raise ValueError("stale prepared chart: source version mismatch")
        result=[]
        for x,y,k in zip(self._factors,other._factors,self.chart.curvatures):
            if k==0:
                result.append(_flat_d2(x[0],y[0])); continue
            u,rx,sa=x; v,ry,sb=y
            result.append(_half_distance_sq(u,v,rx,ry,sa,sb,k))
        return _finite(np.stack(result,axis=-1),"prepared squared factor distance")


def _contexts(context, anchor_count: int) -> np.ndarray:
    context = _finite(context, "context shares")
    if context.ndim < 1 or context.shape[-1] != anchor_count:
        raise ValueError("context has wrong anchor width")
    if np.any(context < 0) or not np.allclose(context.sum(axis=-1), 1.0, atol=1e-12, rtol=0):
        raise ValueError("context shares must form a probability simplex")
    return context


def _fit_positive(design: np.ndarray, target: np.ndarray, initial: np.ndarray, ridge: float, floor: float) -> np.ndarray:
    """Deterministic small NNLS-ridge by cyclic coordinate descent.

    Every model arm solves the same objective and sees exactly the same data.
    Returns a strict positive floor; no dimension can silently disappear.
    """
    if not math.isfinite(ridge) or ridge <= 0 or not math.isfinite(floor) or floor <= 0:
        raise ValueError("ridge and floor must be finite and positive")
    gram = design.T @ design
    gram.flat[::gram.shape[0]+1] += ridge
    rhs = design.T @ target + ridge*initial
    w = np.maximum(initial, floor).copy()
    for _ in range(4000):
        prev = w.copy()
        for j in range(len(w)):
            w[j] = max(floor, w[j] + (rhs[j] - gram[j]@w) / gram[j,j])
        if np.max(np.abs(w-prev)) <= 1e-10*(1+np.max(np.abs(w))):
            return w
    raise RuntimeError("metric fit failed to converge; refuse to publish weights")


def _ids(values: Iterable[str]) -> tuple[str, ...]:
    values = tuple(values)
    if not values or any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("at least one nonempty evidence ID required")
    if len(set(values)) != len(values):
        raise ValueError("duplicate evidence ID")
    return values


@dataclass(frozen=True, eq=False)
class EffectBatch:
    """Immutable paired interventions and independent source-group IDs supplied by caller.

    Repeated observations of one group are allowed, but do not constitute independent
    witnesses.  The fit groups by source to avoid up-weighting duplicate windows.
    No generated hypothesis is a HKB fact. `source_version` is caller-owned and is
    explicitly checked at use; this class does not authenticate HKB receipts.
    """
    left: np.ndarray
    right: np.ndarray
    context: np.ndarray
    effect_squared: np.ndarray
    evidence_ids: tuple[str, ...]
    source_groups: tuple[str, ...]
    source_version: str

    def __post_init__(self):
        x, y = _finite(self.left, "left"), _finite(self.right, "right")
        c, target = _finite(self.context, "context"), _finite(self.effect_squared, "effect")
        if x.ndim != 2 or y.shape != x.shape or not len(x) or c.ndim != 2 or c.shape[0] != len(x) or c.shape[1] == 0 or target.shape != (len(x),):
            raise ValueError("expected N x D pairs, N x K context, N effects")
        if np.any(target < 0):
            raise ValueError("effect squared cannot be negative")
        _contexts(c, c.shape[1])
        ids = _ids(self.evidence_ids)
        groups = tuple(self.source_groups)
        if len(ids) != len(x) or len(groups) != len(x) or any(not isinstance(g,str) or not g.strip() for g in groups):
            raise ValueError("one evidence ID and source group per row")
        if not isinstance(self.source_version, str) or not self.source_version.strip():
            raise ValueError("source version required")
        for name,value in (("left",x),("right",y),("context",c),("effect_squared",target)):
            object.__setattr__(self,name,_readonly(value))
        object.__setattr__(self,"evidence_ids",ids)
        object.__setattr__(self,"source_groups",groups)

    def group_weights(self) -> np.ndarray:
        unique, inv, counts = np.unique(self.source_groups, return_inverse=True, return_counts=True)
        # every group contributes equal total squared-error mass
        return 1.0/counts[inv]


def assert_independent_batches(*batches: EffectBatch) -> None:
    groups: set[str] = set()
    evidence: set[str] = set()
    for batch in batches:
        if groups.intersection(batch.source_groups) or evidence.intersection(batch.evidence_ids):
            raise ValueError("source/evidence leakage across independent splits")
        groups.update(batch.source_groups)
        evidence.update(batch.evidence_ids)


@dataclass(frozen=True, eq=False)
class ContextMetric:
    chart: ProductChart
    weights: np.ndarray  # [anchor, factor]
    source_version: str
    evidence_ids: tuple[str, ...]
    floor: float = 1e-5

    def __post_init__(self):
        weights = _finite(self.weights,"metric weights")
        if weights.ndim != 2 or weights.shape[1] != len(self.chart.dims) or not len(weights):
            raise ValueError("one weight per anchor and factor")
        if not math.isfinite(self.floor) or self.floor <= 0 or np.any(weights < self.floor):
            raise ValueError("metric weights must exceed strict positive floor")
        if not isinstance(self.source_version,str) or not self.source_version.strip():
            raise ValueError("source version required")
        object.__setattr__(self,"weights",_readonly(weights))
        object.__setattr__(self,"evidence_ids",_ids(self.evidence_ids))

    @property
    def numeric_nbytes(self) -> int:
        """Logical numerical payload only; source IDs and Python overhead excluded."""
        return self.weights.nbytes + 8*(len(self.chart.dims)+len(self.chart.curvatures)+1)

    @property
    def anchor_count(self) -> int:
        return self.weights.shape[0]

    def _check(self, source_version: str) -> None:
        if source_version != self.source_version:
            raise ValueError("stale chart: source version mismatch")

    def _weight_components(self,components,context):
        w=_contexts(context,self.anchor_count)@self.weights
        d2=_finite(np.sum(components*w,axis=-1),"weighted squared distance")
        if np.any((d2==0) & np.any(components>0,axis=-1)):
            raise ValueError("weighted distinct coordinates collapsed below float64 resolution")
        return d2

    def squared_distance(self, left, right, context, *, source_version: str) -> np.ndarray:
        self._check(source_version)
        return self._weight_components(self.chart.squared_components(left,right),context)

    def distance(self, left, right, context, *, source_version: str) -> np.ndarray:
        return np.sqrt(self.squared_distance(left,right,context,source_version=source_version))

    def prepared_squared_distance(self, left: PreparedGeometry, right: PreparedGeometry, context, *, source_version: str) -> np.ndarray:
        self._check(source_version)
        if left.chart!=self.chart or right.chart!=self.chart:
            raise ValueError("prepared chart does not belong to metric")
        return self._weight_components(left.squared_components(right,source_version=source_version),context)

    @classmethod
    def fit(cls, chart: ProductChart, batch: EffectBatch, *, ridge: float=1e-3, floor: float=1e-5) -> ContextMetric:
        features = chart.squared_components(batch.left,batch.right)
        design = (batch.context[:,:,None] * features[:,None,:]).reshape(len(features),-1)
        weight = np.sqrt(batch.group_weights())
        weighted_design=design*weight[:,None]
        if np.linalg.matrix_rank(weighted_design) < weighted_design.shape[1]:
            raise ValueError("unidentified chart weights: rank-deficient evidence")
        for anchor in range(batch.context.shape[1]):
            sources={g for g,v in zip(batch.source_groups,batch.context[:,anchor]) if v>0}
            if len(sources)<2:
                raise ValueError("unidentified context anchor: fewer than two source groups")
        initial = np.ones(design.shape[1])
        fitted = _fit_positive(weighted_design,batch.effect_squared*weight,initial,ridge,floor)
        return cls(chart,fitted.reshape(batch.context.shape[1],-1), batch.source_version, batch.evidence_ids,floor)

    def update_anchor(self, anchor: int, batch: EffectBatch, *, ridge: float=1e-3) -> ContextMetric:
        """Local correction: fit only one anchor; contexts excluding it remain exact.

        Refuse context mixtures involving other anchors for the update, to make its
        locality explicit. Contexts sharing the updated anchor intentionally change.
        A new HKB revision requires a separately reconstructed chart.
        """
        self._check(batch.source_version)
        if not 0 <= anchor < self.anchor_count or batch.context.shape[1] != self.anchor_count:
            raise ValueError("unknown anchor")
        if set(self.evidence_ids).intersection(batch.evidence_ids):
            raise ValueError("already-consumed evidence")
        selector = np.eye(self.anchor_count)[anchor]
        if not np.array_equal(batch.context,np.broadcast_to(selector,batch.context.shape)):
            raise ValueError("local update requires pure target anchor observations")
        features = self.chart.squared_components(batch.left,batch.right)
        weight = np.sqrt(batch.group_weights())
        design=features*weight[:,None]
        if len(set(batch.source_groups))<2 or np.linalg.matrix_rank(design)<design.shape[1]:
            raise ValueError("unidentified anchor revision: insufficient independent support")
        row = _fit_positive(design,batch.effect_squared*weight,self.weights[anchor],ridge,self.floor)
        weights = self.weights.copy(); weights[anchor] = row
        return ContextMetric(self.chart,weights,self.source_version,self.evidence_ids+batch.evidence_ids,self.floor)


@dataclass(frozen=True, eq=False)
class ChartRotation:
    """Factor-local learned orthogonal maps in normal coordinates, not graph search.

    These transforms preserve the metric with a fixed context.  They represent
    ordered relation/orientation changes; disjoint factors commute, arbitrary
    rotations within a factor need not.  No hypothesis becomes a source fact.
    The fit itself does not qualify source provenance: only a source-pinned
    atlas adapter may authorize the use of these transformation witnesses.
    """
    chart: ProductChart
    matrices: tuple[np.ndarray, ...]

    def __post_init__(self):
        if len(self.matrices) != len(self.chart.dims):
            raise ValueError("one rotation per chart factor")
        clean=[]
        for d,r in zip(self.chart.dims,self.matrices):
            r=_finite(r,"rotation")
            if r.shape != (d,d) or not np.allclose(r.T@r,np.eye(d),atol=1e-10,rtol=0) or np.linalg.det(r) < 0.999999999:
                raise ValueError("rotation must be special orthogonal")
            clean.append(_readonly(r))
        object.__setattr__(self,"matrices",tuple(clean))

    @classmethod
    def fit(cls, chart: ProductChart, before, after) -> ChartRotation:
        """Kabsch per factor. Refuse unidentifiable rank-deficient orientation."""
        before,after=chart.validate(before),chart.validate(after)
        if before.ndim != 2 or before.shape != after.shape or len(before) < max(chart.dims):
            raise ValueError("need matched, sufficiently numerous witnesses")
        matrices=[]
        for x,y in zip(chart.blocks(before),chart.blocks(after)):
            cross=x.T@y
            u,s,vh=np.linalg.svd(cross)
            if s[0]==0 or s[-1] <= 1e-10*s[0]:
                raise ValueError("rank-deficient rotation witnesses")
            if np.linalg.det(u@vh)<0:
                u[:,-1]*=-1
            matrices.append(u@vh)
        return cls(chart,tuple(matrices))

    def apply(self, coordinates) -> np.ndarray:
        coordinates=self.chart.validate(coordinates)
        out=np.concatenate([x@r for x,r in zip(self.chart.blocks(coordinates),self.matrices)],axis=-1)
        self.chart.validate(out)
        return out

    def then(self, other: ChartRotation) -> ChartRotation:
        if self.chart != other.chart:
            raise ValueError("cannot compose rotations between unequal charts")
        return ChartRotation(self.chart,tuple(a@b for a,b in zip(self.matrices,other.matrices)))

    def inverse(self) -> ChartRotation:
        return ChartRotation(self.chart,tuple(r.T for r in self.matrices))
