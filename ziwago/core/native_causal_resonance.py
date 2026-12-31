"""HMT-3: isolated harmonic interventions and event-aligned credit.

Pure NumPy contracts. Native execution is in organism/harmonic_native_probe.py.
A finite paired response is not a gradient, and a mapped zone is not a proof
of mediation. Credit is a bounded *proposal* for one plane, never a weight
update, and must be requalified after changing the chart or projection.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from . import adaptive_harmonic_morphogenesis as a

M, N, W, P = a.M, a.N, a.W, a.PLANES
DIM = M * W
EPS = 1e-12


def _array(x, shape=None, *, integer=False):
    v = np.asarray(x)
    if (v.dtype.kind not in ("iu" if integer else "iuf")
            or (shape is not None and v.shape != shape)
            or not np.isfinite(v).all()):
        raise ValueError("invalid finite array or shape")
    return a._ro(v, np.int64 if integer else np.float64)


def _label(x):
    if not isinstance(x, str) or not x.strip():
        raise ValueError("explicit nonempty identity required")
    return x


def _digest(*items):
    """Typed arrays include shape and exact contiguous byte representation."""
    h = hashlib.sha256()
    for x in items:
        if isinstance(x, np.ndarray):
            v = np.ascontiguousarray(x)
            data = json.dumps([v.dtype.str, v.shape]).encode() + b":" + v.tobytes()
        else:
            data = json.dumps(x, sort_keys=True, allow_nan=False).encode()
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


@dataclass(frozen=True)
class HarmonicReceiver:
    geometry: a.HarmonicGeometry
    owner: str
    zones: tuple[int, ...]
    projection_sha: str
    maps: np.ndarray  # [module, plane, native input, sin/cos]

    @property
    def identity(self):
        return _digest(self.geometry.identity, self.owner, self.zones,
                       self.projection_sha, self.maps)


def build_receiver(geometry, projection, *, owner, zones):
    """Restrict the existing native SDR projection to orthonormal planes.

    W_m B_m has [64,8] shape. Residual/source components outside B_m are
    NOT discarded from the native base cue; only the differential is mapped.
    """
    if not isinstance(geometry, a.HarmonicGeometry):
        raise ValueError("explicit HMT-2 chart required")
    owner = _label(owner)
    zones = tuple(a._int(z, "zone") for z in zones)
    if len(zones) != M:
        raise ValueError("eight explicit module-to-zone addresses required")
    raw = np.asarray(projection)
    mat = _array(raw, (DIM, M*N))
    maps = np.empty((M, P, DIM, 2))
    for m in range(M):
        restricted = mat[:, m*N:(m+1)*N] @ a._basis(geometry.frequencies[m]).reshape(N, W)
        maps[m] = restricted.reshape(DIM, P, 2).transpose(1, 0, 2)
    if not np.isfinite(maps).all():
        raise ValueError("receiver restriction overflow")
    return HarmonicReceiver(geometry, owner, zones, _digest(raw), a._ro(maps))


@dataclass(frozen=True)
class PlaneAction:
    receiver_id: str
    owner: str
    source_id: str
    source_tick: int
    module: int
    plane: int
    zone: int
    harmonic_delta: np.ndarray
    native_delta: np.ndarray
    scale: float

    @property
    def identity(self):
        return _digest(self.receiver_id, self.owner, self.source_id, self.source_tick,
                       self.module, self.plane, self.zone, self.harmonic_delta,
                       self.native_delta, self.scale)


def transport_actions(receiver, before, after, receipt, *, max_native_norm):
    """Extract the executed rotation's direct contribution at frozen gains.

    The injection and adaptive gain choice themselves are held fixed. This
    is NOT the full HMT-2 no-rotation counterfactual, which could change both.
    The actions are isolated pairs; do not sum individually admitted gains.
    """
    if not isinstance(receiver, HarmonicReceiver) or not isinstance(receipt, a.ResonanceStepReceipt):
        raise ValueError("receiver and executed HMT-2 step receipt required")
    if not isinstance(before, a.ResonanceState) or not isinstance(after, a.ResonanceState):
        raise ValueError("two HMT-2 states required")
    cap = a._real(max_native_norm, "native intervention cap", EPS)
    if (before.geometry != receiver.geometry or after.geometry != receiver.geometry
            or before.zone_ids != receiver.zones or after.zone_ids != receiver.zones
            or before.owner_id != receiver.owner or after.owner_id != receiver.owner
            or receipt.owner_id != receiver.owner or receipt.tick != after.tick
            or after.tick != before.tick + 1 or after.time_ms <= before.time_ms
            or receipt.elapsed_ms != after.time_ms-before.time_ms
            or receipt.source_id != after.last_source_id
            or receipt.source_id == before.last_source_id
            or after.last_morph_tick != before.last_morph_tick):
        raise ValueError("stale, cross-owner, or migrated HMT-2 receipt")
    _label(receipt.source_id)
    old = _array(before.coordinates, (M,W))
    new = _array(after.coordinates, (M,W))
    status = _array(receipt.status, (M,), integer=True)
    shift = _array(receipt.transport, (M,), integer=True)
    requested = _array(receipt.requested_transport, (M,), integer=True)
    decay = _array(receipt.decay, (M,))
    injection = _array(receipt.injection, (M,))
    if (np.any((status<a.MISSING)|(status>a.ACTIVE))
            or np.any((shift<0)|(shift>=N)|(requested<0)|(requested>=N))
            or np.any((decay<0)|(decay>1)|(injection<0)|(injection>1))
            or len(receipt.transport_status)!=M):
        raise ValueError("invalid executed gain/transport")
    rotated = receiver.geometry.rotate(old, shift)
    attenuation = (1.-injection)*decay
    # Verify the latest retained injection term reconstructs the supplied state.
    # HMT-2 always retains a new nonzero injection at capacity >= 1.
    terms = [t for t in after.terms if t.source_id == receipt.source_id]
    source = np.zeros_like(old)
    if np.any((status==a.ACTIVE)&(injection>0)):
        if (len(terms)!=1 or terms[0].source_tick!=receipt.tick
                or tuple(terms[0].shifts)!=(0,)*M
                or not np.array_equal(terms[0].weights, injection*(status==a.ACTIVE))):
            raise ValueError("latest source term does not match executed receipt")
        source = receiver.geometry.encode(terms[0].bins)
        source[status!=a.ACTIVE]=0.
    elif terms:
        raise ValueError("unexpected source contribution")
    if not np.allclose(new, rotated*attenuation[:,None]+source*injection[:,None],
                       rtol=0., atol=2e-12):
        raise ValueError("HMT-2 state transition does not reproduce")
    effect = (rotated-old)*attenuation[:,None]
    actions = []
    for m in range(M):
        applied = receipt.transport_status[m] == "applied"
        if applied != bool(shift[m]) or (applied and
                (status[m]!=a.ACTIVE or shift[m]!=requested[m])):
            raise ValueError("inconsistent applied transport")
        if not applied:
            continue
        for p in range(P):
            pair = effect[m,2*p:2*p+2]
            delta = receiver.maps[m,p] @ pair
            norm = float(np.linalg.norm(delta))
            if not math.isfinite(norm):
                raise ValueError("nonfinite projected transport norm")
            if norm<=EPS:
                continue
            scale = min(1.,cap/norm)
            actions.append(PlaneAction(receiver.identity, receiver.owner, receipt.source_id,
                receipt.tick, m, p, receiver.zones[m], a._ro(pair*scale),
                a._ro(delta*scale), scale))
    return tuple(actions)


def validate_action(receiver, action):
    if not isinstance(action, PlaneAction) or action.receiver_id!=receiver.identity or action.owner!=receiver.owner:
        raise ValueError("action belongs to another receiver")
    m,p = a._int(action.module,"module"),a._int(action.plane,"plane")
    if m>=M or p>=P or action.zone!=receiver.zones[m]:
        raise ValueError("invalid local credit address")
    _label(action.source_id)
    a._int(action.source_tick,"source tick")
    a._real(action.scale,"scale",EPS,1.)
    pair, delta = _array(action.harmonic_delta,(2,)),_array(action.native_delta,(DIM,))
    norm=float(np.linalg.norm(delta))
    if (not math.isfinite(norm) or norm<=EPS or not np.allclose(delta,receiver.maps[m,p]@pair,
                                                     atol=EPS,rtol=0.)):
        raise ValueError("native differential cannot be reproduced from its plane")


@dataclass(frozen=True)
class EventFrame:
    tick: int
    active_zones: tuple[int, ...]
    zone_spikes: np.ndarray  # counts per zone (batch=1)
    final_source: np.ndarray  # [population], -2 recurrent, -1 empty
    activity: np.ndarray
    phase: str
    chemistry_sha: str
    observed_sha: str  # exact snapshot of raw spike/routing/chemical receipt

    def __post_init__(self):
        a._int(self.tick,"frame tick")
        zones = tuple(a._int(z,"active zone") for z in self.active_zones)
        counts = _array(self.zone_spikes,integer=True)
        tags = _array(self.final_source,integer=True)
        activity = _array(self.activity,tags.shape)
        if (counts.ndim!=1 or not counts.size or np.any(counts<0)
                or len(set(zones))!=len(zones) or any(z>=counts.size for z in zones)
                or tags.ndim!=1 or not tags.size or np.any((tags<-2)|(tags>=counts.size))
                or np.any(activity<0) or not np.array_equal(tags==-1,activity==0)
                or any(counts[z]!=0 for z in range(len(counts)) if z not in zones)
                or any(z not in zones or counts[z]==0 for z in set(tags[tags>=0]))):
            raise ValueError("inconsistent exposure/final Mesh event")
        for field in ("phase","chemistry_sha","observed_sha"):
            _label(getattr(self,field))
        for name,value in (("active_zones",tuple(sorted(zones))),("zone_spikes",counts),
                           ("final_source",tags),("activity",activity)):
            object.__setattr__(self,name,value)

    def status(self, zone):
        if zone not in self.active_zones:
            return "unexposed"
        if self.zone_spikes[zone]==0:
            return "silent"
        return "delivered" if np.any(self.final_source==zone) else "not_delivered"

    @property
    def identity(self):
        return _digest(self.tick,self.active_zones,self.zone_spikes,self.final_source,
                       self.activity,self.phase,self.chemistry_sha,self.observed_sha)


@dataclass(frozen=True)
class Arm:
    start_sha: str
    end_sha: str
    restored_sha: str
    cue: np.ndarray
    vocabulary: tuple[int, ...]
    scores: np.ndarray
    frames: tuple[EventFrame, ...]

    def __post_init__(self):
        for x in (self.start_sha,self.end_sha,self.restored_sha):
            _label(x)
        vocab = tuple(a._int(t,"token ID") for t in self.vocabulary)
        if len(vocab)<2 or len(set(vocab))!=len(vocab):
            raise ValueError("full unique ordered vocabulary required")
        frames = tuple(self.frames)
        if not frames or any(not isinstance(f,EventFrame) for f in frames):
            raise ValueError("missing physical event frames")
        object.__setattr__(self,"vocabulary",vocab)
        object.__setattr__(self,"frames",frames)
        object.__setattr__(self,"cue",_array(self.cue,(DIM,)))
        object.__setattr__(self,"scores",_array(self.scores,(len(vocab),)))

    @property
    def identity(self):
        return _digest(self.start_sha,self.end_sha,self.restored_sha,self.cue,
                       self.vocabulary,self.scores,tuple(f.identity for f in self.frames))


@dataclass(frozen=True)
class Probe:
    origin: str  # 'synthetic' or 'native'; never pool the two
    receiver_id: str
    action_id: str
    anchor_sha: str
    anchor_tick: int
    base: Arm
    sham: Arm
    plus: Arm
    minus: Arm


@dataclass(frozen=True)
class CreditPolicy:
    min_gain: float = 1e-4
    curvature_ratio: float = .25
    protected_slack: float = 1e-6
    min_rival_gap: float = 1e-8
    min_trials: int = 2
    direction_cos: float = .95
    norm_ratio: float = 1.10
    # limit to one plane per action; no additive extrapolation


@dataclass(frozen=True)
class Response:
    origin: str
    action: PlaneAction
    anchor_sha: str
    target: int
    vocabulary: tuple[int, ...]
    status: str
    local_ticks: tuple[int, ...]
    margins: tuple[float, ...] | None
    odd: float | None
    curvature: float | None
    protected_ok: bool


def _check_policy(policy):
    a._real(policy.min_gain,"min gain",EPS)
    a._real(policy.curvature_ratio,"curvature ratio",0.,1.)
    a._real(policy.protected_slack,"protected slack")
    a._real(policy.min_rival_gap,"minimum rival separation",EPS)
    a._int(policy.min_trials,"minimum panel trials",2)
    a._real(policy.direction_cos,"direction cosine",.0,1.)
    a._real(policy.norm_ratio,"norm ratio",1.)


def assess_probe(receiver,action,probe,*,target,policy=CreditPolicy()):
    """Target enters only *after* rollout. Evidence is not a weight gradient."""
    _check_policy(policy)
    validate_action(receiver,action)
    if (probe.origin not in ("native","synthetic") or probe.receiver_id!=receiver.identity
            or probe.action_id!=action.identity or probe.anchor_tick!=action.source_tick):
        raise ValueError("probe does not bind to action and source clock")
    _label(probe.anchor_sha)
    arms = (probe.base,probe.sham,probe.plus,probe.minus)
    target = a._int(target,"target")
    vocab = arms[0].vocabulary
    if target not in vocab or any(x.vocabulary!=vocab for x in arms):
        raise ValueError("unmatched full vocabulary or absent target")
    def result(status, ticks=(), margins=None, odd=None, curvature=None, protected=False):
        return Response(probe.origin,action,probe.anchor_sha,target,vocab,status,ticks,
                        margins,odd,curvature,protected)
    ticks = tuple(f.tick for f in probe.base.frames)
    if (ticks!=tuple(range(probe.anchor_tick+1,probe.anchor_tick+1+len(ticks)))
            or any(tuple(f.tick for f in x.frames)!=ticks for x in arms)
            or any(x.start_sha!=probe.base.start_sha or x.restored_sha!=probe.anchor_sha for x in arms)):
        return result("unmatched_clock_or_rollback")
    if probe.base.identity!=probe.sham.identity:
        return result("sham_mismatch")
    # Verify the realized physical deltas match the proposal. Device dtype
    # rounding is permitted only at a tightly bounded relative residual.
    d = action.native_delta
    tolerance = max(EPS, 1e-4*float(np.linalg.norm(d)))
    if (np.linalg.norm((probe.plus.cue-probe.base.cue)-d)>tolerance
            or np.linalg.norm((probe.minus.cue-probe.base.cue)+d)>tolerance):
        return result("unrealized_intervention")
    pos = vocab.index(target)
    rival_ids = [i for i in range(len(vocab)) if i!=pos]
    rivals = [rival_ids[int(np.argmax(x.scores[rival_ids]))] for x in arms]
    margins = tuple(float(x.scores[pos]-x.scores[i]) for x,i in zip(arms,rivals))
    if not all(math.isfinite(x) for x in margins):
        return result("nonfinite_margin")
    odd = (margins[2]-margins[3])*.5
    curvature = (margins[2]+margins[3])*.5-margins[0]
    def measured(status,local=(),protected=False):
        return result(status,local,margins,odd,curvature,protected)
    if not math.isfinite(odd) or not math.isfinite(curvature):
        return result("nonfinite_margin")
    if any(action.zone>=len(f.zone_spikes) for x in arms for f in x.frames):
        return measured("unmapped_zone")
    # Strict event regime: no route switch or change of final source per cell.
    # Changes are interesting causal boundary observations, not local credit.
    for frames in zip(*(x.frames for x in arms)):
        first=frames[0]
        if any(f.active_zones!=first.active_zones or f.phase!=first.phase
               or f.final_source.shape!=first.final_source.shape
               or f.zone_spikes.shape!=first.zone_spikes.shape
               or not np.array_equal(f.final_source,first.final_source)
               for f in frames[1:]):
            return measured("event_boundary")
    local = tuple(f.tick for f in probe.base.frames if f.status(action.zone)=="delivered")
    if not local:
        states=tuple(f.status(action.zone) for f in probe.base.frames)
        if all(s=="unexposed" for s in states):
            return measured("unexposed")
        if (all(not np.any(f.final_source>=0) for f in probe.base.frames)
                and any(np.any(f.final_source==-2) for f in probe.base.frames)):
            return measured("recurrence_only")
        if "not_delivered" in states:
            return measured("no_local_delivery")
        return measured("observed_silence")
    if any(f.phase!="awake" for x in arms for f in x.frames):
        return measured("not_awake",local)
    if len(set(rivals))!=1 or any(
            x.scores[i]-max(x.scores[j] for j in rival_ids if j!=i)<policy.min_rival_gap
            for x,i in zip(arms,rivals) if len(rival_ids)>1):
        return measured("rival_boundary",local)
    # Protection evaluated for the proposed positive action, NOT the negative
    # diagnostic direction. Retention is independently checked on a panel.
    safe = margins[2]-margins[0]>=-policy.protected_slack
    if abs(curvature)>policy.curvature_ratio*abs(odd):
        return measured("nonlocal_response",local,safe)
    if (margins[2]-margins[0]<policy.min_gain or odd<policy.min_gain
            or margins[0]-margins[3]<policy.min_gain):
        return measured("no_positive_credit",local,safe)
    return measured("qualified",local,safe)


@dataclass(frozen=True)
class Trial:
    action: PlaneAction
    probe: Probe
    target: int


@dataclass(frozen=True)
class CreditRoute:
    origin: str
    action_id: str
    target: int
    min_observed_gain: float
    status: str
    routing: np.ndarray  # [8,4], at most one nonzero entry
    native_delta: np.ndarray  # zero on refusal


def route_credit(receiver, candidate, fit, held, protected, *, target,
                 origin="native", policy=CreditPolicy()):
    """One-plane admission, prospectively on a new source ID and later tick.

    Direction/norm matching is coverage, not a guarantee of transfer. The
    admitted candidate still needs a new native probe before activation.
    No default activation, summation across planes, or native weight writes.
    """
    _check_policy(policy)
    validate_action(receiver,candidate)
    target=a._int(target,"target")
    if origin not in ("native","synthetic"):
        raise ValueError("explicit evidence origin required")
    panels=tuple(tuple(p) for p in (fit,held,protected))
    routing=np.zeros((M,P))
    def out(status,gain=0.):
        return CreditRoute(origin,candidate.identity,target,gain,status,a._ro(routing),
                           a._ro(candidate.native_delta if gain>0 else np.zeros(DIM)))
    if any(len(p)<policy.min_trials for p in panels):
        return out("insufficient_panels")
    if any(not isinstance(t,Trial) for p in panels for t in p):
        raise ValueError("raw action/probe/target trials required")
    # Always assess original evidence at current policy, not cached verdicts.
    panels=tuple(tuple(assess_probe(receiver,t.action,t.probe,target=t.target,
                                    policy=policy) for t in p) for p in panels)
    rows=sum(panels,())
    if (len({r.anchor_sha for r in rows})!=len(rows)
            or len({r.action.source_id for r in rows})!=len(rows)
            or any(r.action.source_id==candidate.source_id or
                   r.action.source_tick>=candidate.source_tick for r in rows)):
        return out("nonprospective_or_reused_evidence")
    if any(r.origin!=origin or r.action.receiver_id!=receiver.identity
           or r.action.module!=candidate.module or r.action.plane!=candidate.plane
           or r.vocabulary!=rows[0].vocabulary for r in rows):
        return out("unmatched_evidence")
    direction=candidate.native_delta
    norm=float(np.linalg.norm(direction))
    for r in rows:
        validate_action(receiver,r.action)
        other=r.action.native_delta
        n=float(np.linalg.norm(other))
        hp,hq=candidate.harmonic_delta,r.action.harmonic_delta
        hn,hm=float(np.linalg.norm(hp)),float(np.linalg.norm(hq))
        if (float(np.dot(direction,other))/(norm*n)<policy.direction_cos
                or max(norm/n,n/norm)>policy.norm_ratio
                or min(hn,hm)<=EPS or float(np.dot(hp,hq))/(hn*hm)<policy.direction_cos
                or max(hn/hm,hm/hn)>policy.norm_ratio):
            return out("outside_directional_coverage")
    if any(r.target!=target or r.status!="qualified" for r in panels[0]+panels[1]):
        return out("fit_or_held_refused")
    if any(not r.protected_ok or r.status not in ("qualified","no_positive_credit","nonlocal_response")
           for r in panels[2]):
        return out("protected_refused")
    gain=min(r.margins[2]-r.margins[0] for r in panels[0]+panels[1])
    routing[candidate.module,candidate.plane]=1.
    return out("candidate_for_reprobe",gain)
