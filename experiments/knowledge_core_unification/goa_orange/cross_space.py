"""Read-only local HKB atlas with explicit overlap and contextual rigid maps.

The caller supplies query packets for a bounded set of local regions (e.g. from
Yellow). No graph expansion, decoder, ZAP or factual write occurs. A region
uses verified HKB facet observations, not guessed entity embeddings. All
geometry is candidate-only and must be rebuilt/requalified before downstream
consumption if the owner may have changed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import sqrt

import numpy as np

from ..hkb.body import Frame, KnowledgeBody
from ..hkb.contract import LABELS, Query, encode, name, require


# Orthonormal coordinates on the simplex affine plane (two real dimensions,
# preserving exactly the Euclidean chord distance between triadic weights).
_SIMPLEX = np.array(((1 / sqrt(2), 1 / sqrt(6)),
                     (-1 / sqrt(2), 1 / sqrt(6)),
                     (0., -2 / sqrt(6))), dtype=np.float64)
_SIMPLEX.flags.writeable = False
_MAX_REGIONS = 32
_MAX_REQUESTS = 4096
_MAX_PACKET_BYTES = 16 << 20


def _sha(data):
    return sha256(data).hexdigest()


def _vec(x):
    return tuple(map(float, x))


@dataclass(frozen=True)
class RegionSpec:
    key: str
    scope: str
    context: str
    time: int
    labels: tuple[str, ...]
    packets: tuple[bytes, ...]

    def __post_init__(self):
        for v in (self.key, self.scope, self.context):
            name(v)
        require(type(self.time) is int and 0 <= self.time < 1 << 53, "time")
        require(type(self.labels) is tuple and 0 < len(self.labels) <= 64
                and all(v in LABELS for v in self.labels)
                and len(set(self.labels)) == len(self.labels), "unique HKB facets")
        require(type(self.packets) is tuple and 0 < len(self.packets) <= _MAX_REQUESTS
                and all(type(p) is bytes for p in self.packets), "bounded packets")


@dataclass(frozen=True)
class Receipt:
    """One typed query and its complete exact read frame (including refusals)."""
    packet: bytes
    frame: Frame

    @property
    def key(self):
        return _sha(self.packet)

    @property
    def roles(self):
        q = Query.parse(self.packet)
        o = q.orientations[0]
        return q.scope, q.context, q.time, o.predicate, o.from_role, o.identity, o.to_role


@dataclass(frozen=True)
class Point:
    identity: str
    anchor: str
    coordinate: tuple[float, ...]
    evidence: tuple[Receipt, ...]
    execution_permitted: bool = field(default=False, init=False)

    @property
    def pins(self):
        return tuple(sorted({p for r in self.evidence for p in r.frame.pins}))

    @property
    def roles(self):
        return tuple(r.roles for r in self.evidence)

    def wire(self):
        return dict(identity=self.identity, anchor=self.anchor,
                    coordinate=self.coordinate,
                    # Bind the actual referenced frame, not only its query key.
                    evidence=[(r.key, _sha(r.frame.wire())) for r in self.evidence],
                    execution_permitted=False)


@dataclass(frozen=True)
class Region:
    spec: RegionSpec
    points: tuple[Point, ...]
    refusals: tuple[tuple[str, str], ...]
    # The receipt set includes rejected and duplicate claims as well as admitted
    # points: a later formerly-unknown query becoming observed changes the map.
    receipts: tuple[Receipt, ...]
    execution_permitted: bool = field(default=False, init=False)

    @property
    def width(self):
        return 2 * len(self.spec.labels)

    @property
    def pins(self):
        return tuple(sorted({p for r in self.receipts for p in r.frame.pins}))

    def point(self, anchor):
        for p in self.points:
            if p.anchor == anchor:
                return p
        raise KeyError("anchor not admitted in this region")

    def wire(self):
        s = self.spec
        return dict(version="goa.cross-space-region.v2", key=s.key, scope=s.scope, context=s.context, time=s.time,
                    labels=s.labels, points=[p.wire() for p in self.points],
                    refusals=self.refusals,
                    receipts=[(r.key, _sha(r.frame.wire())) for r in self.receipts],
                    execution_permitted=False)

    @property
    def digest(self):
        return _sha(encode(self.wire()))


@dataclass(frozen=True)
class Atlas:
    namespace: str
    regions: tuple[Region, ...]
    hkb_calls: int
    hkb_inspected: int
    execution_permitted: bool = field(default=False, init=False)

    def region(self, key):
        for r in self.regions:
            if r.spec.key == key:
                return r
        raise KeyError("region not in this map")

    @property
    def digest(self):
        return _sha(encode(dict(version="goa.cross-space.v2", namespace=self.namespace,
                                regions=[r.wire() for r in self.regions],
                                execution_permitted=False)))

    @property
    def coordinate_bytes(self):
        return 8 * sum(len(p.coordinate) for r in self.regions for p in r.points)

    @property
    def receipt_bytes(self):
        # Unique canonical HKB packets+frames, not Python object overhead.
        seen = {}
        for r in self.regions:
            for p in r.receipts:
                seen[p.packet] = p
        return sum(len(p.packet) + len(p.frame.wire()) for p in seen.values())


def _coordinate(frame, labels):
    if frame.status != "observed" or frame.anchor is None or frame.identity is None:
        return None, frame.status
    # Refuse conflicting/unsupported facet values; unknown is never zero.
    facts = {label: (status, weights, groups)
             for label, status, weights, groups in frame.facets}
    if not all(label in facts and facts[label][0] == "observed"
               and facts[label][1] is not None for label in labels):
        return None, "incomplete_or_conflicting_facets"
    rows = np.asarray([facts[label][1] for label in labels], dtype=np.float64)
    if rows.shape != (len(labels), 3) or not np.isfinite(rows).all():
        return None, "invalid_facet_geometry"
    return _vec((rows @ _SIMPLEX).reshape(-1)), "observed"


def _region(spec, receipts):
    candidates = {}
    refusals = []
    for r in receipts:
        f = r.frame
        x, status = _coordinate(f, spec.labels)
        if x is None:
            refusals.append((r.key, status))
        else:
            candidates.setdefault(f.anchor, []).append((f.identity, x, r))
    points = []
    for anchor, data in sorted(candidates.items()):
        identity, x, _ = data[0]
        if any(other != identity or c != x for other, c, _ in data):
            # Two observed relation contexts may assign incompatible values to
            # one identity. Do not silently average or choose the latest.
            refusals.extend((r.key, "conflicting_local_anchor") for _, _, r in data)
            continue
        points.append(Point(identity, anchor, x, tuple(r for _, _, r in data)))
    return Region(spec, tuple(points), tuple(sorted(refusals)), receipts)


def _region_evidence_consistent(region, anchors=None):
    """Diagnostic structure check only, NOT current source qualification.

    Public snapshots may be constructed by callers. Refuse numerically
    using detached/forged Point.evidence outside the region receipt table,
    including changed group labels. This cannot authenticate a fabricated
    table; live exact extract/requalify remains mandatory.
    """
    if anchors is None:
        return _region(region.spec,region.receipts)==region
    wanted=set(anchors)
    receipts=tuple(r for r in region.receipts if r.frame.anchor in wanted)
    expected=_region(region.spec,receipts)
    try:return all(region.point(k)==expected.point(k)for k in anchors)
    except KeyError:return False


def extract(body, specs: tuple[RegionSpec, ...], *, max_requests=_MAX_REQUESTS):
    """Materialize local HKB domains in one bounded single-writer read.

    The canonical query returns explicit directional roles and source pins.
    Repeated identical packets across overlapping regions share one read.
    This function does not search for queries; callers supply them.
    """
    require(type(body) is KnowledgeBody, "explicit HKB owner required")
    require(type(specs) is tuple and 0 < len(specs) <= _MAX_REGIONS
            and all(type(s) is RegionSpec for s in specs)
            and len({s.key for s in specs}) == len(specs), "bounded unique regions")
    require(type(max_requests) is int and 0 < max_requests <= _MAX_REQUESTS
            and sum(len(s.packets) for s in specs) <= max_requests
            and sum(len(p) for s in specs for p in s.packets) <= _MAX_PACKET_BYTES,
            "request budget")
    # Validate all packets before any data read. Canonicalization uses the
    # existing HKB wire interface; direction and context remain explicit.
    requests = []
    for s in sorted(specs, key=lambda x: x.key):
        packets = set()
        for p in s.packets:
            q = Query.parse(p)
            require((q.scope, q.context, q.time) == (s.scope, s.context, s.time)
                    and len(q.orientations) == 1, "wrong or ambiguous local context")
            packets.add(q.wire())
        requests.append((s, tuple(sorted(packets))))
    cache = {}
    regions = []
    for s, packets in requests:
        for p in packets:
            if p not in cache:
                cache[p] = Receipt(p, body.read(p))
        regions.append(_region(s, tuple(cache[p] for p in packets)))
    return Atlas(body._owner.namespace, tuple(regions), len(cache),
                 sum(r.frame.inspected for r in cache.values()))


@dataclass(frozen=True)
class SubregionSpec:
    source: str
    key: str
    labels: tuple[str, ...]


def derive_subregions(atlas, specs):
    """Add nested/overlapping *facet* subspaces without extra HKB reads.

    This is an explicit new geometry view, not a learned identification of
    unrelated axes. A subspace may admit a previously incomplete point when
    every requested facet of the same original read was observed. It never
    fills a dimension that was absent. The parent's regions remain unchanged.
    Different-width charts can be paired through their declared same-width
    overlap, leaving other directions entirely outside the returned map.
    """
    from dataclasses import replace
    require(type(atlas) is Atlas and type(specs) is tuple
            and 0 < len(specs) <= _MAX_REGIONS
            and len(atlas.regions)+len(specs) <= _MAX_REGIONS
            and all(type(s) is SubregionSpec for s in specs)
            and len({s.key for s in specs}) == len(specs)
            and not {s.key for s in specs} & {r.spec.key for r in atlas.regions},
            "unique bounded subregions")
    new = []
    for s in specs:
        prior = atlas.region(s.source)
        require(type(s.labels) is tuple and set(s.labels) <= set(prior.spec.labels),
                "only explicit parent facets may be selected")
        region = replace(prior.spec, key=s.key, labels=s.labels)
        new.append(_region(region, prior.receipts))
    # Bound total future read qualification work, including overlap.
    require(sum(len(r.spec.packets) for r in (*atlas.regions, *new)) <= _MAX_REQUESTS,
            "subregion request budget")
    return Atlas(atlas.namespace, tuple(sorted((*atlas.regions, *new), key=lambda r:r.spec.key)),
                 0, 0)


@dataclass(frozen=True)
class Freshness:
    current: bool
    hkb_calls: int
    hkb_inspected: int
    execution_permitted: bool = field(default=False, init=False)


def requalify(body, atlas, *, regions=None):
    """Rebuild exact observed and refused reads, not merely a pin presence check.

    Requalification is scoped to the passed region set, so unrelated facts
    elsewhere may change. Geometry recomputation also detects forged local
    coordinates. A caller must explicitly discard any stale map.
    """
    require(type(body) is KnowledgeBody and type(atlas) is Atlas, "typed HKB owner and atlas")
    if body._owner.namespace != atlas.namespace:
        return Freshness(False, 0, 0)
    if regions is None:
        prior = atlas.regions
    else:
        require(type(regions) is tuple and 0 < len(regions)
                and len(regions) == len(set(regions)), "explicit region set")
        prior = tuple(atlas.region(k) for k in sorted(regions))
    rebuilt = extract(body, tuple(r.spec for r in prior))
    # Compare exact reconstructed region contents as well as digest. A
    # caller may construct public frozen dataclasses with replaced point
    # evidence even when its separate receipt table is unchanged.
    return Freshness(all(a == b and a.digest == b.digest for a, b in zip(prior, rebuilt.regions, strict=True)),
                     rebuilt.hkb_calls, rebuilt.hkb_inspected)


@dataclass(frozen=True)
class RigidMap:
    source: str
    target: str
    source_digest: str
    target_digest: str
    fit_anchors: tuple[str, ...]
    validation_anchors: tuple[str, ...]
    rotation: tuple[tuple[float, ...], ...]
    translation: tuple[float, ...]
    fit_rms: float
    validation_rms: float
    validation_max: float
    min_singular_ratio: float
    tolerance: float
    rank_threshold: float
    execution_permitted: bool = field(default=False, init=False)

    @property
    def nbytes(self):
        return 8 * (sum(map(len, self.rotation)) + len(self.translation))

    @property
    def digest(self):
        from dataclasses import asdict
        return _sha(encode(dict(version="goa.rigid.v2", **asdict(self))))

    def apply(self, x):
        """Pure diagnostic transform; no source freshness assertion."""
        a = np.asarray(x, dtype=np.float64)
        require(a.shape == (len(self.rotation),) and np.isfinite(a).all(),
                "finite point of matching dimension")
        return _vec(a @ np.asarray(self.rotation) + self.translation)


@dataclass(frozen=True)
class Alignment:
    status: str
    candidate: RigidMap | None
    hkb_calls: int = 0
    execution_permitted: bool = field(default=False, init=False)


def align(atlas, source, target, *, fit_anchors, validation_anchors, tolerance=.02,
          min_rank_ratio=1e-4):
    """Fit a full-rank rigid map from explicit, independently reserved anchors.

    Source and target have separate coordinate charts; common identity is
    certified by the HKB's anchor digest, never inferred by nearest neighbour.
    No graph routing: this operates on one explicitly selected pair. No
    reflection or scale assumptions leak into HKB (O(d), including reflection).
    """
    require(type(atlas) is Atlas and source != target, "distinct atlas regions")
    a, b = atlas.region(source), atlas.region(target)
    d = a.width
    require(d == b.width and a.spec.scope == b.spec.scope, "same scope/equal width")
    require(type(fit_anchors) is tuple and type(validation_anchors) is tuple
            and len(fit_anchors) == len(set(fit_anchors))
            and len(validation_anchors) == len(set(validation_anchors))
            and not set(fit_anchors) & set(validation_anchors)
            and isinstance(tolerance, (float, int))
            and np.isfinite(tolerance) and 0 < tolerance
            and isinstance(min_rank_ratio, (float, int))
            and np.isfinite(min_rank_ratio) and 0 < min_rank_ratio <= 1,
            "disjoint anchors and finite validation tolerance")
    if len(fit_anchors) < d + 1 or len(validation_anchors) < 2:
        return Alignment("insufficient_anchors", None)
    if not set(fit_anchors + validation_anchors) <= (
            {p.anchor for p in a.points} & {p.anchor for p in b.points}):
        return Alignment("unverified_overlap", None)
    if not _region_evidence_consistent(a) or not _region_evidence_consistent(b):
        return Alignment("inconsistent_region_evidence",None)
    # Independent validation groups are required, not just distinct keys.
    def groups(anchors):
        return {p[2] for k in anchors for r in (a, b) for p in r.point(k).pins}
    if groups(fit_anchors) & groups(validation_anchors):
        return Alignment("nonindependent_validation_groups", None)
    x = np.asarray([a.point(k).coordinate for k in fit_anchors], dtype=np.float64)
    y = np.asarray([b.point(k).coordinate for k in fit_anchors], dtype=np.float64)
    xc, yc = x.mean(axis=0), y.mean(axis=0)
    u, s, vt = np.linalg.svd((x - xc).T @ (y - yc), full_matrices=False)
    ratio = float(s[-1] / s[0]) if s[0] > 1e-14 else 0.
    if ratio < min_rank_ratio:
        return Alignment("rank_deficient_overlap", None)
    r = u @ vt
    t = yc - xc @ r
    fit_error = np.linalg.norm(x @ r + t - y, axis=1)
    xv = np.asarray([a.point(k).coordinate for k in validation_anchors])
    yv = np.asarray([b.point(k).coordinate for k in validation_anchors])
    val_error = np.linalg.norm(xv @ r + t - yv, axis=1)
    if max(float(np.max(fit_error)), float(np.max(val_error))) > tolerance:
        return Alignment("inconsistent_context_geometry", None)
    result = RigidMap(source, target, a.digest, b.digest, fit_anchors, validation_anchors,
                      tuple(_vec(row) for row in r), _vec(t),
                      float(np.sqrt(np.mean(fit_error**2))),
                      float(np.sqrt(np.mean(val_error**2))), float(np.max(val_error)),
                      ratio, float(tolerance), float(min_rank_ratio))
    return Alignment("candidate_only", result)


@dataclass(frozen=True)
class ProjectedPoint:
    status: str
    identity: str | None = None
    anchor: str | None = None
    coordinate: tuple[float, ...] = ()
    pins: tuple = ()
    typed_roles: tuple = ()
    atlas_digest: str | None = None
    map_digest: str | None = None
    source_labels: tuple[str, ...] = ()
    target_labels: tuple[str, ...] = ()
    hkb_calls: int = 0
    hkb_inspected: int = 0
    execution_permitted: bool = field(default=False, init=False)


@dataclass(frozen=True)
class ProjectionBatch:
    status: str
    points: tuple[ProjectedPoint, ...] = ()
    hkb_calls: int = 0
    hkb_inspected: int = 0
    execution_permitted: bool = field(default=False, init=False)


def project_batch_current(body, atlas, transform, anchors, *, min_rank_ratio=None):
    """Qualify two regions and rebuild a map exactly once for a bounded batch.

    This avoids re-reading the same HKB witnesses for each projected point.
    The returned point-specific evidence still includes its own source path
    and the map's calibration/validation anchors. Batch-level counters are
    the actual number of unique HKB reads, never summed per output point.
    """
    require(type(transform) is RigidMap and type(atlas) is Atlas, "typed map")
    require(type(anchors) is tuple and 0 < len(anchors) <= _MAX_REQUESTS
            and len(anchors) == len(set(anchors)), "bounded unique projected anchors")
    if min_rank_ratio is not None:
        require(isinstance(min_rank_ratio,(float,int)) and np.isfinite(min_rank_ratio)
                and min_rank_ratio >= transform.rank_threshold,
                "cannot weaken the original rank guard")
    # Reconstruct the original map exactly; a stricter caller threshold can
    # additionally deny the map without changing its digest.
    if min_rank_ratio is not None and transform.min_singular_ratio < min_rank_ratio:
        return ProjectionBatch("insufficient_rank_for_consumer")
    try:
        a, b = atlas.region(transform.source), atlas.region(transform.target)
    except KeyError:
        return ProjectionBatch("wrong_map_generation")
    if (a.digest, b.digest) != (transform.source_digest, transform.target_digest):
        return ProjectionBatch("wrong_map_generation")
    fresh = requalify(body, atlas, regions=(transform.source, transform.target))
    if not fresh.current:
        return ProjectionBatch("stale_hkb_regions", hkb_calls=fresh.hkb_calls,
                               hkb_inspected=fresh.hkb_inspected)
    rebuilt = align(atlas, transform.source, transform.target,
                    fit_anchors=transform.fit_anchors,
                    validation_anchors=transform.validation_anchors,
                    tolerance=transform.tolerance, min_rank_ratio=transform.rank_threshold)
    if rebuilt.candidate is None or rebuilt.candidate.digest != transform.digest:
        return ProjectionBatch("unqualified_transform", hkb_calls=fresh.hkb_calls,
                               hkb_inspected=fresh.hkb_inspected)
    dependencies = [r.point(k) for k in transform.fit_anchors+transform.validation_anchors
                    for r in (a, b)]
    shared_pins = {p for obj in dependencies for p in obj.pins}
    shared_roles = {role for obj in dependencies for role in obj.roles}
    points = []
    atlas_digest, map_digest = atlas.digest, transform.digest
    for anchor in anchors:
        try:
            source = a.point(anchor)
        except KeyError:
            points.append(ProjectedPoint("unverified_source_anchor", anchor=anchor))
            continue
        pins = tuple(sorted(shared_pins | set(source.pins)))
        roles = tuple(sorted(shared_roles | set(source.roles)))
        points.append(ProjectedPoint("candidate_only", source.identity, source.anchor,
                                     transform.apply(source.coordinate), pins, roles,
                                     atlas_digest, map_digest,
                                     a.spec.labels, b.spec.labels))
    admitted = sum(p.status=="candidate_only" for p in points)
    status = "candidate_only" if admitted==len(points) else "partially_admitted" if admitted else "no_admitted_anchors"
    return ProjectionBatch(status, tuple(points), fresh.hkb_calls, fresh.hkb_inspected)


def project_current(body, atlas, transform, anchor, *, min_rank_ratio=None):
    """Current candidate-only projection of one point, preserving source paths."""
    from dataclasses import replace
    batch = project_batch_current(body, atlas, transform, (anchor,),
                                  min_rank_ratio=min_rank_ratio)
    if batch.points:
        return replace(batch.points[0], hkb_calls=batch.hkb_calls,
                       hkb_inspected=batch.hkb_inspected)
    return ProjectedPoint(batch.status, hkb_calls=batch.hkb_calls,
                          hkb_inspected=batch.hkb_inspected)
