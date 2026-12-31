"""Stage 7: exact-time source-resolved factorial credit, never a plasticity write.

Receipts are caller attestations, not cryptographic proof of an experiment.
A final MESH source tag is distinct from a zonal proposal or recurrent residue.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from collections import Counter
import math
import numpy as np
from .semantic_atlas import _sha, _text, _vec
from .experience import _hex
from .intrinsic import upper_binomial

ARMS = ("00", "01", "10", "11", "repeat00")


@dataclass(frozen=True)
class Scope:
    runtime: str
    operator: str  # exact composition revision/digest, or explicit observed-only protocol digest
    regime: str    # fixed input schedule, gain, source resolution and horizon
    origin: str
    zones: int
    cells: int
    horizon: int

    def __post_init__(self):
        _text(self.runtime)
        _hex(self.operator)
        _text(self.regime)
        if self.origin not in ("native", "synthetic"):
            raise ValueError("explicit evidence origin")
        for value, maximum in ((self.zones, 64), (self.cells, 4096), (self.horizon, 128)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError("bounded physical geometry")
        if self.zones * self.cells * self.horizon > 2**20:
            raise ValueError("bounded evidence footprint")


@dataclass(frozen=True)
class Tick:
    tick: int
    phase: str
    active: tuple
    spikes: tuple  # actual nonzero counts by source zone
    source: tuple  # exact final source after competition, -1 none, -2 recurrent
    mesh: tuple    # same frame/cell ordering, not normalized across ticks

    def __post_init__(self):
        if type(self.tick) is not int or self.tick < 1:
            raise ValueError("physical time")
        _text(self.phase)
        for k in ("active", "spikes", "source", "mesh"):
            object.__setattr__(self, k, tuple(getattr(self, k)))
        if any(type(x) is not int or x < 0 for x in self.active + self.spikes):
            raise ValueError("integer zone metadata")
        if tuple(sorted(set(self.active))) != self.active:
            raise ValueError("canonical route")
        if any(type(x) is not int or x < -2 for x in self.source):
            raise ValueError("exact final source IDs")
        if len(self.source) != len(self.mesh):
            raise ValueError("source/population width mismatch")
        if any(isinstance(x, bool) or not math.isfinite(float(x)) or abs(x) > 1e6 for x in self.mesh):
            raise ValueError("finite bounded mesh values")
        object.__setattr__(self, "mesh", tuple(map(float, self.mesh)))

    @property
    def zones(self):
        # A nonzero MESH value from a final zone source **with current spike
        # evidence from that zone**, not a recurrent membrane residue.
        return tuple(sorted({z for z, v in zip(self.source, self.mesh)
                             if z >= 0 and v != 0 and z in self.active and self.spikes[z] > 0}))

    def response(self, scope):
        y = np.zeros((scope.zones, scope.cells))
        z, v = np.asarray(self.source), np.asarray(self.mesh)
        for i in self.zones:
            mask = z == i
            y[i, mask] = v[mask]
        return y


@dataclass(frozen=True)
class Trace:
    scope: Scope
    group: str
    state: str
    source: str
    arm: str
    cue: tuple
    start: int
    ticks: tuple

    def __post_init__(self):
        if type(self.scope) is not Scope:
            raise ValueError("exact event scope")
        _text(self.group)
        _hex(self.state)
        _hex(self.source)
        _text(self.arm)
        object.__setattr__(self, "cue", _vec(self.cue))
        if type(self.start) is not int or self.start < 0:
            raise ValueError("start clock")
        ts = tuple(self.ticks)
        object.__setattr__(self, "ticks", ts)
        if len(ts) != self.scope.horizon or any(type(t) is not Tick for t in ts):
            raise ValueError("complete physical window required")
        for i,t in enumerate(ts, 1):
            if (t.tick != self.start+i or len(t.spikes) != self.scope.zones
                    or len(t.mesh) != self.scope.cells
                    or any(z >= self.scope.zones for z in t.active+t.source)):
                raise ValueError("frame clock/source geometry mismatch")


def bundle(traces, arms):
    traces = tuple(traces)
    if len(traces) != len(arms) or any(type(t) is not Trace for t in traces):
        raise ValueError("complete trace bundle")
    first = traces[0]
    if (tuple(t.arm for t in traces) != tuple(arms)
            or any((t.scope,t.group,t.state,t.start) !=
                   (first.scope,first.group,first.state,first.start) for t in traces)
            or len({t.source for t in traces}) != len(traces)):
        raise ValueError("mismatched or reused acquisition receipts")
    return traces


def matched(traces, minimum=2, coverage=.5):
    """Align absolute physical ticks (no dynamic time warping / first-event shift).

    Common source-zone set and route and phase are required; cell pattern may
    change. Coverage denominator is the union of actual source events.
    """
    traces = tuple(traces)
    if len(traces) < 2 or any(type(t) is not Trace for t in traces):
        raise ValueError("matched requires at least two exact traces")
    first = traces[0]
    # Fresh verification can use another group, but it must replay the same
    # absolute clock, physical scope and starting state with distinct receipts.
    if (any((t.scope,t.state,t.start)!=(first.scope,first.state,first.start) for t in traces)
            or len({t.source for t in traces})!=len(traces)):
        raise ValueError("matched absolute clock/state/scope or reused source")
    if type(minimum) is not int or minimum<1 or type(coverage) not in (int,float) or not math.isfinite(coverage) or not 0<=coverage<=1:
        raise ValueError("matched support policy")
    s = first.scope
    union = 0
    selected = []
    latencies = []
    counts = []
    for t in traces:
        ids = [f.tick for f in t.ticks if f.zones]
        latencies.append(ids[0]-t.start if ids else None)
        counts.append(len(ids))
    for i, frames in enumerate(zip(*(t.ticks for t in traces))):
        zones = [f.zones for f in frames]
        union += any(zones)
        if zones[0] and all(z == zones[0] for z in zones) and all(
                (f.phase, f.active) == (frames[0].phase, frames[0].active) for f in frames):
            selected.append(i)
    frac = len(selected)/max(1,union)
    diag = dict(matched_ticks=[traces[0].ticks[i].tick for i in selected],
                event_ticks=counts, first_event_offsets=latencies,
                union_ticks=union, coverage=frac,
                recurrent_only_ticks=[sum(not f.zones and any(z == -2 and v != 0
                                           for z,v in zip(f.source,f.mesh)) for f in t.ticks) for t in traces])
    if not union:
        return None, "no_final_zonal_event", diag
    if len(selected) < minimum or frac < coverage:
        return None, "event_or_route_mismatch", diag
    # Retain exact event/cell axes until contrast; average across common ticks.
    out = np.stack([np.stack([t.ticks[i].response(s) for i in selected]) for t in traces])
    return out, "matched", diag


@dataclass(frozen=True)
class Factorial:
    traces: tuple
    def __post_init__(self):
        t = bundle(self.traces, ARMS)
        if t[0].cue != t[4].cue or len({x.cue for x in t[:4]}) != 4:
            raise ValueError("distinct factorial arms and exact repeated baseline")
        object.__setattr__(self, "traces", t)

    @property
    def scope(self): return self.traces[0].scope
    @property
    def group(self): return self.traces[0].group
    @property
    def sources(self): return tuple(t.source for t in self.traces)


def repeat_consistent(a,b):
    # A rollback repeat must not silently lose events outside the matched
    # subset. Compare full per-tick routing, source mapping and responses.
    if any((u.tick,u.phase,u.active,u.source,u.spikes)!=(v.tick,v.phase,v.active,v.source,v.spikes)
           for u,v in zip(a.ticks,b.ticks)):
        return False
    x=np.asarray([u.mesh for u in a.ticks]);y=np.asarray([v.mesh for v in b.ticks])
    return float(np.linalg.norm(x-y))/max(float(np.linalg.norm(x)),1e-12)<=.01


def contrast(group):
    """Source-resolved observed intervention interaction (not zone necessity)."""
    y, status, diag = matched(group.traces)
    if not repeat_consistent(group.traces[0],group.traces[4]):
        return None, "unstable_repeat", diag
    if y is None:
        return None, status, diag
    base = max(float(np.linalg.norm(y[:4])), 1e-12)
    repeat = float(np.linalg.norm(y[4]-y[0])/base)
    mixed = (y[3]-y[2]-y[1]+y[0])
    strength = float(np.linalg.norm(mixed)/base)
    diag.update(repeat_relative=repeat, interaction_relative=strength)
    if repeat > .01:
        return None, "unstable_repeat", diag
    if strength < .05 or strength < 5*repeat:
        return None, "no_resolved_interaction", diag
    # Non-cancelling per-zone event energy; directions are mean signed effects.
    masses = np.linalg.norm(mixed.transpose(1,0,2).reshape(group.scope.zones,-1), axis=1)
    diag["source_mass_fraction"] = (masses/max(float(masses.sum()),1e-12)).tolist()
    return mixed.mean(axis=0), "observed_interaction", diag


def _independent(groups, scope, seen_groups=(), seen_sources=()):
    groups = tuple(groups)
    if not 1 <= len(groups) <= 256:
        raise ValueError("bounded independent groups")
    g,s=set(seen_groups),set(seen_sources)
    for x in groups:
        if type(x) is not Factorial or x.scope != scope or x.group in g or s.intersection(x.sources):
            raise ValueError("scope/group/source reuse")
        g.add(x.group);s.update(x.sources)
    return groups, tuple(sorted(g)), tuple(sorted(s))


@dataclass(frozen=True)
class CreditGate:
    scope: Scope
    directions: tuple
    admitted_zones: tuple
    groups: tuple
    sources: tuple
    qualified: bool
    calibration: tuple  # n, accepted, disagreements (zero coverage remains refusal)

    def __post_init__(self):
        if type(self.scope) is not Scope or type(self.qualified) is not bool:
            raise ValueError("exact gate scope/status")
        d=np.asarray(self.directions,dtype=float)
        if d.shape!=(self.scope.zones,self.scope.cells) or not np.isfinite(d).all():
            raise ValueError("gate direction geometry")
        object.__setattr__(self,"directions",tuple(map(tuple,d)))
        z=tuple(self.admitted_zones)
        if tuple(sorted(set(z)))!=z or any(type(i) is not int or not 0<=i<self.scope.zones for i in z):
            raise ValueError("gate zone identities")
        object.__setattr__(self,"admitted_zones",z)
        groups,sources=tuple(self.groups),tuple(self.sources)
        if len(set(groups))!=len(groups) or len(set(sources))!=len(sources) or len(sources)!=5*len(groups):
            raise ValueError("unique calibration receipts")
        for group in groups:_text(group)
        for source in sources:_hex(source)
        object.__setattr__(self,"groups",groups)
        object.__setattr__(self,"sources",sources)
        n,a,b=self.calibration
        if any(type(x) is not int for x in (n,a,b)) or not 0<=b<=a<=n or n<1:
            raise ValueError("gate calibration counts")
        derived=bool(z and a>=12 and a/n>=.5 and upper_binomial(b,a)<=.25)
        if self.qualified!=derived:
            raise ValueError("gate qualification conflicts with calibration")
        object.__setattr__(self,"calibration",(n,a,b))

    def evaluate(self, group):
        _independent((group,), self.scope, self.groups, self.sources)
        v,status,diag=contrast(group)
        if v is None:
            return dict(status=status, credits=None, **diag)
        agree=_agree(v,self.directions,self.admitted_zones)
        return dict(status=("source_credit_candidate" if self.qualified and agree else
                            "unqualified_or_direction_mismatch"),
                    credits={str(z):diag["source_mass_fraction"][z] for z in self.admitted_zones}
                    if self.qualified and agree else None,
                    **diag)


def _agree(v, directions, zones):
    if not zones:
        return False
    d=np.asarray(directions)
    for z in zones:
        den=float(np.linalg.norm(v[z])*np.linalg.norm(d[z]))
        if den <= 1e-12 or float(v[z]@d[z])/den < .8:
            return False
    return True


def calibrate(scope, fit, cal):
    """Freeze directions on fit only. Calibrate complete independent groups."""
    fit,g,s=_independent(fit,scope)
    cal,g,s=_independent(cal,scope,g,s)
    results=[contrast(x) for x in fit]
    data=[(v,d) for v,status,d in results if v is not None]
    directions=np.zeros((scope.zones,scope.cells))
    zones=[]
    if len(data)>=8:
        directions=np.mean([v for v,_ in data],axis=0)
        # Source mass support and directional agreement both fit-only.
        for z in range(scope.zones):
            supported=sum(d["source_mass_fraction"][z]>=.15 for _,d in data)
            aligned=sum(_agree(v,directions,(z,)) for v,_ in data)
            if supported>=.8*len(data) and aligned>=.8*len(data):
                zones.append(z)
    admitted=bad=0
    statuses=Counter()
    for x in cal:
        v,status,_=contrast(x)
        statuses[status]+=1
        if v is not None and zones:
            admitted+=1
            bad+=not _agree(v,directions,zones)
    upper=upper_binomial(bad,admitted)
    ok=bool(zones and admitted>=12 and admitted/len(cal)>=.5 and upper<=.25)
    gate=CreditGate(scope,tuple(map(tuple,directions)),tuple(zones),g,s,ok,(len(cal),admitted,bad))
    return gate,dict(qualified=ok,fit_groups=len(fit),fit_observed=len(data),
                     calibration_groups=len(cal),admitted=admitted,disagreements=bad,
                     upper95=upper,admitted_zones=zones,calibration_statuses=dict(statuses))
