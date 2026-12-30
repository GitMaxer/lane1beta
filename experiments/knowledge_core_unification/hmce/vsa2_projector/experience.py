"""Bounded unlabeled experience acquisition; geometric candidates, never facts.

Source attestations are supplied by the caller. Numeric geometry cannot verify
the authenticity, independence or semantic meaning of a source.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import math
import numpy as np

from .semantic_atlas import Catalog, Observation, Refused, _sha, _text, _vec

VERSION = "vsa2.experience-morphogenesis.v1"


def _hex(value):
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("lowercase SHA256 required")
    return value


@dataclass(frozen=True)
class Witness:
    group: str
    source_sha: str
    sensor: str
    context: str
    point: tuple
    origin: str = "observed"

    def __post_init__(self):
        for v in (self.group, self.sensor, self.context):
            _text(v)
        _hex(self.source_sha)
        object.__setattr__(self, "point", _vec(self.point))
        if self.origin not in ("observed", "inferred"):
            raise ValueError("explicit provenance required")

    def observation(self):
        return Observation(self.group, _sha(asdict(self)), self.context, self.point, self.origin)


@dataclass(frozen=True)
class DiscoveryPolicy:
    max_rows: int = 1024
    max_proposals: int = 8
    neighbors: int = 4
    density_scale: float = 1.35
    held_radius_factor: float = 1.5
    held_margin: float = .15

    def __post_init__(self):
        if (type(self.max_rows) is not int or not 64 <= self.max_rows <= 2048
                or type(self.max_proposals) is not int or not 1 <= self.max_proposals <= 16
                or type(self.neighbors) is not int or not 2 <= self.neighbors <= 16
                or not math.isfinite(self.density_scale) or not 1 <= self.density_scale <= 2
                or not math.isfinite(self.held_radius_factor) or not 1 <= self.held_radius_factor <= 2
                or not math.isfinite(self.held_margin) or not 0 < self.held_margin < 1):
            raise ValueError("bounded discovery policy")


def _batch(catalog, context, sensor, parts, limit):
    parts = tuple(tuple(p) for p in parts)
    if sum(map(len, parts)) > limit:
        raise Refused("experience budget exceeded")
    prior = json.loads(catalog.snapshot())["payload"]
    used = {g for item in prior["charts"] + prior["links"] for g in item["groups"]}
    groups, sources, points = set(), set(), set()
    for part in parts:
        for w in part:
            if (type(w) is not Witness or w.context != context or w.sensor != sensor
                    or w.origin != "observed"):
                raise Refused("only same-sensor/context observed witnesses qualify")
            # Refuse even identical point copies, not just reused names.
            feature = _sha(w.point)
            if w.group in groups or w.source_sha in sources or feature in points or _sha(w.group) in used:
                raise Refused("duplicate/familiar source group, source digest or observation")
            groups.add(w.group); sources.add(w.source_sha); points.add(feature)
    return tuple(tuple(sorted(part, key=lambda w: w.group)) for part in parts)


def _protection(catalog, context, protect):
    routes = [(w, catalog.route(w.point, context)) for w in protect]
    if any(r.status != "routed" for _, r in routes):
        raise Refused("protected cues must initially route")
    expected = {r for r in catalog.active() if catalog.chart(r).context == context}
    supplied = {r.candidates[0].chart for _, r in routes}
    if expected != supplied:
        raise Refused("fresh cue protection required for every active chart in scope")
    return routes


def _check_routes(draft, protected, *, lineage=False):
    for w, before in protected:
        orig = before.candidates[0].chart
        after = draft.route(w.point, w.context)
        if after.status != "routed":
            raise Refused("protected active cue would abstain")
        new = after.candidates[0].chart
        if new != orig:
            if not lineage:
                raise Refused("protected active cue would change chart")
            addr = draft.pin(orig, w.observation())
            draft.transport(addr, new)  # checks descendant and support
        # Original chart remains archived; decoded content must still match.
        x = draft.chart(new).decode(after.candidates[0].coords)
        if np.linalg.norm(np.asarray(x) - w.point) > 1e-8:
            raise Refused("protected coordinate reconstruction failed")


def _components(x, p, minimum):
    """Fit-only core graph. Non-core points are noise, not chained bridges."""
    if len(x) < max(minimum, p.neighbors + 1):
        return [], None, len(x)
    dist_sq = np.maximum(0., np.sum(x*x, axis=1)[:,None] +
                         np.sum(x*x, axis=1)[None,:] - 2*x@x.T)
    np.fill_diagonal(dist_sq, np.inf)
    kth = np.sqrt(np.partition(dist_sq, p.neighbors-1, axis=1)[:,p.neighbors-1])
    radius = float(np.median(kth)*p.density_scale)
    if not math.isfinite(radius) or radius <= 1e-10:
        return [], radius, len(x)
    adjacent = dist_sq <= radius*radius
    core = adjacent.sum(1) >= p.neighbors
    remaining = set(np.flatnonzero(core).tolist())
    groups = []
    while remaining:
        todo = [min(remaining)]; remaining.remove(todo[0]); members = []
        while todo:
            i = todo.pop(); members.append(i)
            nxt = remaining.intersection(np.flatnonzero(adjacent[i]).tolist())
            remaining.difference_update(nxt); todo.extend(sorted(nxt, reverse=True))
        if len(members) >= minimum:
            groups.append(sorted(members))
    groups.sort(key=lambda g:g[0])
    return groups, radius, len(x)-sum(map(len, groups))


def discover(catalog, context, sensor, fit, cal, contrast, *, protect=(),
             policy=DiscoveryPolicy(), protected_reads=()):
    """Learn candidate neighborhood inventory without semantic class labels.

    Only unknown fit/cal cues are candidates. Calibration assignment freezes
    fit centers/radii; independently reviewed contrast is geometric
    negative evidence, not evidence that a semantic concept is absent. Caller must
    keep test groups outside this API. Existing active cues retain their route.
    """
    if type(catalog) is not Catalog:
        raise ValueError("explicit catalog")
    fit, cal, contrast, protect = _batch(catalog, context, sensor,
        (fit, cal, contrast, protect), policy.max_rows)
    guarded = _protection(catalog, context, protect)
    base = catalog.digest()
    draft = catalog.fork()
    report = dict(version=VERSION, authority="geometric_candidate_only",
        fit_n=len(fit), cal_n=len(cal), contrast_n=len(contrast), protected_n=len(protect),
        rejected=[], born=[], m_before=base, m_after=base)
    statuses = {"fit":{}, "cal":{}}
    def unknown(rows, name):
        out = []
        for w in rows:
            status = catalog.route(w.point, context).status
            statuses[name][status] = statuses[name].get(status, 0) + 1
            if status == "unknown":
                out.append(w)
        return out
    f, c = unknown(fit, "fit"), unknown(cal, "cal")
    report["input_routes"] = statuses
    x = np.asarray([w.point for w in f]).reshape((-1,64))
    clusters, radius, noise = _components(x, policy, catalog.policy.min_fit)
    report.update(fit_components=len(clusters), fit_noise=noise, fit_radius=radius)
    if len(clusters) > policy.max_proposals:
        report["rejected"].append("proposal_budget_exhausted")
        return report
    if not clusters:
        report["rejected"].append("no_dense_fit_component")
        return report
    centers = np.stack([x[g].mean(0) for g in clusters])
    radii = np.array([max(float(np.quantile(np.linalg.norm(x[g]-mu,axis=1),.95)),
                          1e-10)*policy.held_radius_factor
                     for g,mu in zip(clusters,centers)])
    assigned = [[] for _ in clusters]; held_unknown = 0
    for w in c:
        scores = np.linalg.norm(centers-w.point,axis=1)/radii
        order = np.argsort(scores,kind="stable")
        if scores[order[0]] > 1 or (len(order)>1 and
                scores[order[1]]-scores[order[0]] <= policy.held_margin):
            held_unknown += 1
        else:
            assigned[int(order[0])].append(w)
    report["cal_unassigned"] = held_unknown
    report["cal_component_counts"] = list(map(len, assigned))
    for k,g in enumerate(clusters):
        # A cal assignment is only a prediction made by frozen fit geometry.
        positives = assigned[k]
        negatives = list(contrast)  # disjoint from every future positive partition
        candidate = draft.fork()
        try:
            ref = candidate.birth(context,[f[i].observation() for i in g],
                [w.observation() for w in positives],[w.observation() for w in negatives])
            _check_routes(candidate, guarded)
            # Other already accepted new clusters also must retain their cal route.
            for old_k, old_ref in report["born"]:
                for w in assigned[old_k]:
                    prev = draft.route(w.point, context)
                    if prev.status == "routed" and prev.candidates[0].chart == old_ref:
                        new = candidate.route(w.point,context)
                        if new.status != "routed" or new.candidates[0].chart != old_ref:
                            raise Refused("birth interferes with staged calibrated component")
            # A support ellipsoid alone is not enough: actual routing must qualify.
            qualified = sum((r := candidate.route(w.point,context)).status == "routed"
                            and r.candidates[0].chart == ref for w in positives)
            if qualified/len(positives) < catalog.policy.coverage:
                raise Refused("held component does not win qualified route")
            draft = candidate
            report["born"].append((k,ref))
        except Refused as e:
            report["rejected"].append({"component":k,"reason":str(e)})
    if report["born"]:
        report["m_after"] = catalog.publish(draft,expected_digest=base,protected_reads=protected_reads)
    report["born"] = [{"component":k,"space":asdict(ref)} for k,ref in report["born"]]
    return report


def morph_split(catalog, context, sensor, fit, cal, contrast, *, protect,
                policy=DiscoveryPolicy(), protected_reads=()):
    """Use new experience to propose an unlabeled split of existing neighborhoods.

    No automatic relation inheritance: a chart with learned links is held for
    explicit requalification through Stage 2. Protect routing to descendants.
    """
    fit,cal,contrast,protect = _batch(catalog,context,sensor,
        (fit,cal,contrast,protect),policy.max_rows)
    guarded = _protection(catalog,context,protect)
    base = catalog.digest(); draft = catalog.fork(); accepted=[]; rejected=[]
    for ref in catalog.active():
        chart = catalog.chart(ref)
        if chart.context != context:
            continue
        def admitted(rows):
            return [w for w in rows if (r:=catalog.route(w.point,context)).status=="routed"
                    and r.candidates[0].chart==ref]
        f,c = admitted(fit),admitted(cal)
        if any(l["source"]==asdict(ref) for l in json.loads(draft.snapshot())["payload"]["links"]):
            rejected.append({"space":asdict(ref),"reason":"relation_requalification_required"})
            continue
        candidate=draft.fork()
        try:
            refs,metrics=candidate.split(ref,[w.observation() for w in f],
                [w.observation() for w in c],[w.observation() for w in contrast])
            _check_routes(candidate,guarded,lineage=True)
            draft=candidate
            accepted.append({"parent":asdict(ref),"children":[asdict(r) for r in refs],**metrics})
        except Refused as e:
            rejected.append({"space":asdict(ref),"reason":str(e)})
    after=catalog.publish(draft,expected_digest=base,protected_reads=protected_reads) if accepted else base
    return dict(version=VERSION, authority="geometric_candidate_only",
        m_before=base,m_after=after,protected_n=len(protect),accepted=accepted,rejected=rejected)
