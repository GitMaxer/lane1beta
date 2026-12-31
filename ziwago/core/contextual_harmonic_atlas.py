"""HMT-5: geometric, evidence-partitioned local engram atlas.

Context is an ordered 8 x 4 x 2 harmonic field plus observed native event
regime and pre-decision chemistry/cue. Never flatten harmonic geometry into
a single cosine; no target is needed for retrieval. Only disjoint, measured
neighborhoods are admitted. Native execution lives in harmonic_atlas_probe.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import numpy as np

from . import native_causal_resonance as h
from . import adaptive_harmonic_morphogenesis as a
from . import threshold_harmonic_plasticity as t

SCHEMA="hmt5-context-atlas-v1"


@dataclass(frozen=True)
class AtlasPolicy:
    capacity_per_plane: int=4
    max_radius: float=.20
    radius_slack: float=.025
    separation: float=.01
    min_observed_modules: int=4
    max_pair_error: float=1e-8

    def __post_init__(self):
        cap=a._int(self.capacity_per_plane,"context capacity",1)
        if cap>16:
            raise ValueError("bounded context capacity <=16")
        object.__setattr__(self,"capacity_per_plane",cap)
        n=a._int(self.min_observed_modules,"observed modules",1)
        if n>h.M:
            raise ValueError("observed modules exceed geometry")
        object.__setattr__(self,"min_observed_modules",n)
        for k in ("max_radius","radius_slack","separation","max_pair_error"):
            object.__setattr__(self,k,a._real(getattr(self,k),k,0.,1.))
        if not 0.<self.radius_slack<=self.max_radius:
            raise ValueError("positive context slack within radius cap required")


@dataclass(frozen=True)
class Context:
    origin: str
    receiver_id: str
    action_id: str
    source_id: str
    tick: int
    module: int
    plane: int
    anchor_sha: str
    harmonic_proof_sha: str
    status: tuple[int,...]
    harmonics: np.ndarray  # [8,4,2] block-local Euclidean chart
    pair_error: np.ndarray
    chemistry: a.ResonanceChemistry
    previous_frame: h.EventFrame
    cue: np.ndarray  # independent safety feature, not the harmonic chart

    def __post_init__(self):
        object.__setattr__(self,"status",tuple(a._int(s,"source status") for s in self.status))
        object.__setattr__(self,"harmonics",h._array(self.harmonics,(h.M,h.P,2)))
        object.__setattr__(self,"pair_error",h._array(self.pair_error,(h.M,h.P)))
        object.__setattr__(self,"cue",h._array(self.cue,(h.DIM,)))

    @property
    def identity(self):
        return h._digest(self.origin,self.receiver_id,self.action_id,self.source_id,self.tick,
            self.module,self.plane,self.anchor_sha,self.harmonic_proof_sha,self.status,
            self.harmonics,self.pair_error,asdict(self.chemistry),
            self.previous_frame.identity,self.cue)


def capture_context(receiver,before,after,receipt,action,chemistry,previous_frame,cue,*,
                    anchor_sha,origin="synthetic"):
    """Build from a reproduced HMT-2 transition, not a free context label.

    The caller owns the source history. The native adapter separately checks
    actual prior physical Mesh frame and runtime boundary; Python objects
    alone are not cryptographic source authentication.
    """
    h.validate_action(receiver,action)
    full=h.transport_actions(receiver,before,after,receipt,max_native_norm=1e12)
    q=next((x for x in full if (x.module,x.plane)==(action.module,action.plane)),None)
    if (q is None or q.source_id!=action.source_id or q.source_tick!=action.source_tick
            or q.scale!=1. or not np.allclose(q.harmonic_delta*action.scale,
            action.harmonic_delta,rtol=0.,atol=h.EPS)
            or not np.allclose(q.native_delta*action.scale,action.native_delta,rtol=0.,atol=h.EPS)):
        raise ValueError("context action is not the executed HMT-2 local transport")
    t._chemistry(receiver,chemistry,action.source_tick)
    if chemistry.time_ms!=after.time_ms or not isinstance(previous_frame,h.EventFrame):
        raise ValueError("unmatched harmonic/physical context clock")
    proof=h._digest(asdict(receipt),before.coordinates,after.coordinates,
                    after.pair_error_bound)
    c=Context(origin,receiver.identity,action.identity,action.source_id,action.source_tick,
        action.module,action.plane,anchor_sha,proof,receipt.status,
        np.asarray(after.coordinates).reshape(h.M,h.P,2),after.pair_error_bound,
        chemistry,previous_frame,cue)
    _validate_context(receiver,c)
    return c


def _validate_context(receiver,c):
    if (not isinstance(c,Context) or c.receiver_id!=receiver.identity
            or c.origin not in ("native","synthetic")):
        raise ValueError("context belongs to another receiver/origin")
    m,p=a._int(c.module,"module"),a._int(c.plane,"plane")
    tick=a._int(c.tick,"context tick")
    if (m>=h.M or p>=h.P or len(c.status)!=h.M or
            any(x not in (a.MISSING,a.SILENT,a.ACTIVE) for x in c.status)
            or c.status[m]!=a.ACTIVE or np.any(c.pair_error<0.)):
        raise ValueError("malformed context chart")
    # HMT-2 convex source amplitudes bound each physical harmonic pair.
    if np.any(np.linalg.norm(c.harmonics,axis=-1)>a.PAIR_NORM_BOUND+1e-10):
        raise ValueError("harmonic context exceeds bounded source chart")
    t._chemistry(receiver,c.chemistry,tick)
    f=c.previous_frame
    if (not isinstance(f,h.EventFrame) or f.tick!=tick or
            max(receiver.zones)>=len(f.zone_spikes) or
            np.any(f.zone_spikes>len(f.final_source))):
        raise ValueError("invalid prior physical event frame")
    norm=float(np.linalg.norm(c.cue))
    if not math.isfinite(norm) or norm<=h.EPS:
        raise ValueError("zero/nonfinite context cue")
    for x in (c.action_id,c.source_id,c.anchor_sha,c.harmonic_proof_sha):
        h._label(x)


def _supported(receiver,c,policy):
    return (c.chemistry.awake and c.previous_frame.phase=="awake" and
            receiver.zones[c.module] in c.previous_frame.active_zones and
            sum(x!=a.MISSING for x in c.status)>=policy.min_observed_modules and
            float(np.max(c.pair_error))<=policy.max_pair_error)


@dataclass(frozen=True)
class Distance:
    status: str
    value: float | None
    harmonic: float | None=None
    events: float | None=None
    chemistry: float | None=None
    cue: float | None=None


def context_distance(receiver,x,y,*,policy=AtlasPolicy()):
    """Max of fixed-scale Euclidean plane metrics and independent native gates.

    Equal discrete exposure regimes are required. The maximum (not average)
    prevents one orthogonal plane's discrepancy disappearing in 64D cosine.
    Radius separation uses this fixed metric, not sample-dependent scaling.
    """
    for c in (x,y):
        _validate_context(receiver,c)
    if (x.origin!=y.origin or (x.module,x.plane)!=(y.module,y.plane)):
        return Distance("unmatched_context",None)
    if not _supported(receiver,x,policy) or not _supported(receiver,y,policy):
        return Distance("insufficient_context",None)
    fx,fy=x.previous_frame,y.previous_frame
    regimes=lambda f: tuple(f.status(z) for z in receiver.zones)
    if (x.status!=y.status or fx.active_zones!=fy.active_zones or
            regimes(fx)!=regimes(fy) or fx.final_source.shape!=fy.final_source.shape
            or fx.zone_spikes.shape!=fy.zone_spikes.shape):
        return Distance("different_event_regime",None)
    present=np.asarray(x.status)!=a.MISSING
    harmonic=float(np.max(np.linalg.norm(x.harmonics[present]-y.harmonics[present],axis=-1))) / a.PAIR_NORM_BOUND
    # Compare density of previous raw spikes, actually delivered local
    # source cells, and recurrence. Do not equate missing to zero evidence.
    def density(f):
        n=len(f.final_source)
        return np.asarray([*(f.zone_spikes[list(receiver.zones)]/n),
            *(np.count_nonzero(f.final_source==z)/n for z in receiver.zones),
            np.count_nonzero(f.final_source==-2)/n])
    events=float(np.max(np.abs(density(fx)-density(fy))))
    def chemical(c):
        return np.asarray([*c.availability,*(a._sat(getattr(c,k)) for k in ("ach","ne","da","ht","f_mod"))])
    chem=float(np.max(np.abs(chemical(x.chemistry)-chemical(y.chemistry))))
    nx,ny=float(np.linalg.norm(x.cue)),float(np.linalg.norm(y.cue))
    cue=max(float(np.linalg.norm(x.cue/nx-y.cue/ny))/2.,abs(math.log(nx)-math.log(ny)))
    return Distance("comparable",max(harmonic,events,chem,cue),harmonic,events,chem,cue)


def _distance(receiver,x,y,policy):
    d=context_distance(receiver,x,y,policy=policy)
    return math.inf if d.value is None else d.value


@dataclass(frozen=True)
class ContextCase:
    context: Context
    learning: t.LearningCase


@dataclass(frozen=True)
class AtlasEntry:
    entry_id: str
    prototype: Context  # actual fit medoid, never a phase-average fiction
    radius: float
    plasticity: t.PlasticityState
    evidence_sha: str


@dataclass(frozen=True)
class Atlas:
    receiver_id: str
    origin: str
    tick: int
    revision: int
    policy: AtlasPolicy
    threshold_policy: t.ThresholdPolicy
    slots: tuple[tuple[AtlasEntry,...],...]

    @property
    def identity(self):
        return h._digest(self.receiver_id,self.origin,self.tick,self.revision,
            asdict(self.policy),asdict(self.threshold_policy),
            [[(e.entry_id,e.prototype.identity,e.radius,e.plasticity.identity,e.evidence_sha)
              for e in slot] for slot in self.slots])


def initial_atlas(receiver,*,tick,origin="native",policy=AtlasPolicy(),
                  threshold_policy=t.ThresholdPolicy()):
    if origin not in ("native","synthetic"):
        raise ValueError("explicit evidence origin")
    return Atlas(receiver.identity,origin,a._int(tick,"atlas tick"),0,policy,
                 threshold_policy,((),)*(h.M*h.P))


def _entry_id(prototype):
    return h._digest("hmt5-context",prototype.identity,prototype.module,prototype.plane)


def _validate_atlas(receiver,atlas):
    if (not isinstance(atlas,Atlas) or atlas.receiver_id!=receiver.identity
            or atlas.origin not in ("native","synthetic") or len(atlas.slots)!=h.M*h.P
            or not isinstance(atlas.policy,AtlasPolicy) or
            not isinstance(atlas.threshold_policy,t.ThresholdPolicy)):
        raise ValueError("incompatible atlas")
    a._int(atlas.tick,"atlas tick");a._int(atlas.revision,"atlas revision")
    entries=[]
    for i,slot in enumerate(atlas.slots):
        if len(slot)>atlas.policy.capacity_per_plane:
            raise ValueError("context slot capacity exceeded")
        if tuple(e.entry_id for e in slot)!=tuple(sorted(e.entry_id for e in slot)):
            raise ValueError("noncanonical context ordering")
        for e in slot:
            _validate_context(receiver,e.prototype)
            t._validate_state(receiver,e.plasticity)
            c=e.prototype
            if (not _supported(receiver,c,atlas.policy) or c.origin!=atlas.origin
                    or c.module*h.P+c.plane!=i or e.entry_id!=_entry_id(c)
                    or e.plasticity.origin!=atlas.origin or e.plasticity.tick>atlas.tick
                    or e.plasticity.tick<=c.tick or e.plasticity.slots[i] is None
                    or sum(x is not None for x in e.plasticity.slots)!=1
                    or not 0.<e.radius<=atlas.policy.max_radius):
                raise ValueError("invalid local atlas entry")
            h._label(e.evidence_sha)
            entries.append(e)
        for i0,x in enumerate(slot):
            for y in slot[i0+1:]:
                if (_distance(receiver,x.prototype,y.prototype,atlas.policy)
                        <=x.radius+y.radius+atlas.policy.separation):
                    raise ValueError("overlapping context neighborhoods")
    if (len({e.entry_id for e in entries})!=len(entries)
            or sum(e.plasticity.revision for e in entries)!=atlas.revision
            or (entries and max(e.plasticity.tick for e in entries)!=atlas.tick)):
        raise ValueError("atlas revision ledger mismatch")


def _bind_case(receiver,case,policy):
    if not isinstance(case,ContextCase) or not isinstance(case.learning,t.LearningCase):
        raise ValueError("raw contextual case required")
    c,s=case.context,case.learning.sweep
    _validate_context(receiver,c);h.validate_action(receiver,s.action)
    if (c.origin!=s.origin or c.action_id!=s.action.identity or c.source_id!=s.action.source_id
            or c.tick!=s.action.source_tick or c.anchor_sha!=s.anchor_sha
            or (c.module,c.plane)!=(s.action.module,s.action.plane) or c.chemistry!=s.chemistry
            or not s.samples or any(not np.array_equal(c.cue,x.probe.base.cue) for x in s.samples)):
        raise ValueError("context does not bind to raw sweep at same anchor")
    return _supported(receiver,c,policy)


@dataclass(frozen=True)
class AtlasReceipt:
    status: str
    address: tuple[int,int]
    entry_id: str | None
    radius: float | None
    plasticity_status: str | None
    before_sha: str
    after_sha: str


def consolidate_atlas(receiver,atlas,fit,held,protected,confirmation,chemistry):
    """Birth/renew one measured context; never merge, evict or blend silently."""
    _validate_atlas(receiver,atlas)
    if not isinstance(confirmation,ContextCase):
        raise ValueError("new independent contextual confirmation required")
    c=confirmation.context
    _validate_context(receiver,c)
    m,p=c.module,c.plane;idx=m*h.P+p
    address=(m,p);slot=atlas.slots[idx]
    def refuse(status,entry=None,radius=None,plasticity=None):
        return atlas,AtlasReceipt(status,address,entry,radius,plasticity,atlas.identity,atlas.identity)
    fit,held,protected=tuple(fit),tuple(held),tuple(protected)
    tn=atlas.threshold_policy.min_trials
    if min(len(fit),len(held),len(protected))<tn:
        return refuse("insufficient_panels")
    rows=fit+held+protected+(confirmation,)
    if not all(_bind_case(receiver,row,atlas.policy) for row in rows):
        return refuse("insufficient_context")
    if any(row.context.origin!=atlas.origin for row in rows):
        return refuse("mixed_origin")
    if any(row.context.tick<=atlas.tick for row in rows):
        return refuse("stale_context")
    if any((row.context.module,row.context.plane)!=address for row in rows):
        return refuse("different_plane")
    learn=fit+held+(confirmation,)
    # Each incumbent context must have genuinely observed protected cases.
    # This is no proof of cross-context native retention; it is an additional
    # coverage gate over HMT-4's actual amplitude/score retention checks.
    for e in slot:
        if not any(_distance(receiver,e.prototype,row.context,atlas.policy)<=e.radius
                   for row in protected):
            return refuse("incumbent_context_unprotected",e.entry_id,e.radius)
    covers=[e for e in slot if all(_distance(receiver,e.prototype,row.context,atlas.policy)<=e.radius
                                   for row in learn)]
    partial=[e for e in slot if any(_distance(receiver,e.prototype,row.context,atlas.policy)<=e.radius
                                   for row in learn)]
    old=None
    if len(covers)==1:
        old=covers[0];prototype=old.prototype;radius=old.radius
        prior=old.plasticity
    elif covers or partial:
        return refuse("cross_context_panel")
    else:
        if len(slot)>=atlas.policy.capacity_per_plane:
            return refuse("context_capacity")
        # Fit-only minimax medoid. Held/fresh cannot expand the radius.
        candidates=[]
        for row in fit:
            distances=[_distance(receiver,row.context,q.context,atlas.policy) for q in fit]
            candidates.append((max(distances),row.context.identity,row.context))
        extent,_,prototype=min(candidates,key=lambda v:(v[0],v[1]))
        radius=extent+atlas.policy.radius_slack
        if radius>atlas.policy.max_radius or not math.isfinite(radius):
            return refuse("fit_context_scattered")
        if any(_distance(receiver,prototype,row.context,atlas.policy)>radius
               for row in held+(confirmation,)):
            return refuse("held_context_outside_radius")
        if any(_distance(receiver,prototype,e.prototype,atlas.policy)
               <=radius+e.radius+atlas.policy.separation for e in slot):
            return refuse("context_overlap")
        prior=t.initial_plasticity(receiver,tick=atlas.tick,origin=atlas.origin)
    new,receipt=t.consolidate(receiver,prior,[x.learning for x in fit],[x.learning for x in held],
        [x.learning for x in protected],confirmation.learning,chemistry,policy=atlas.threshold_policy)
    if new is prior:
        return refuse("plasticity_refused",None if old is None else old.entry_id,radius,receipt.status)
    eid=_entry_id(prototype)
    evidence=h._digest(atlas.identity,eid,radius,receipt.evidence_sha,
                       [x.context.identity for x in rows])
    entry=AtlasEntry(eid,prototype,radius,new,evidence)
    slots=list(atlas.slots)
    slots[idx]=tuple(sorted([e for e in slot if old is None or e.entry_id!=old.entry_id]+[entry],
                            key=lambda e:e.entry_id))
    result=Atlas(atlas.receiver_id,atlas.origin,chemistry.tick,atlas.revision+1,
                 atlas.policy,atlas.threshold_policy,tuple(slots))
    _validate_atlas(receiver,result)
    return result,AtlasReceipt("born" if old is None else receipt.status,address,eid,radius,
                              receipt.status,atlas.identity,result.identity)


@dataclass(frozen=True)
class AtlasRead:
    status: str
    entry_id: str | None
    distance: float | None
    gain: float
    action: h.PlaneAction | None
    atlas_sha: str
    context_sha: str


def retrieve(receiver,atlas,context,action,*,origin="native"):
    """Target-free associative read; at most one context and one plane."""
    _validate_atlas(receiver,atlas);_validate_context(receiver,context);h.validate_action(receiver,action)
    c=context
    def out(status,entry=None,d=None,gain=0.,q=None):
        return AtlasRead(status,entry,d,gain,q,atlas.identity,c.identity)
    if (c.action_id!=action.identity or c.tick!=action.source_tick or c.source_id!=action.source_id
            or (c.module,c.plane)!=(action.module,action.plane)):
        raise ValueError("query action/context binding mismatch")
    if c.origin!=atlas.origin or origin!=atlas.origin:
        return out("mixed_origin")
    if c.tick<=atlas.tick:
        return out("stale_context")
    if not _supported(receiver,c,atlas.policy):
        return out("insufficient_context")
    idx=action.module*h.P+action.plane
    hits=[]
    for e in atlas.slots[idx]:
        d=_distance(receiver,c,e.prototype,atlas.policy)
        if d<=e.radius:
            hits.append((e,d))
    if not hits:
        return out("unknown_context")
    if len(hits)!=1:
        return out("ambiguous_context")
    e,d=hits[0]
    read=t.prepare_reactivation(receiver,e.plasticity,action,c.chemistry,
        cue_norm=float(np.linalg.norm(c.cue)),origin=origin,policy=atlas.threshold_policy)
    return out(read.status,e.entry_id,d,read.gain,read.action)


def export_atlas(receiver,atlas):
    _validate_atlas(receiver,atlas)
    slots=[[dict(entry_id=e.entry_id,prototype=t._json_data(e.prototype),radius=e.radius,
                plasticity=t.export_engram_state(receiver,e.plasticity),evidence_sha=e.evidence_sha)
            for e in slot] for slot in atlas.slots]
    body=dict(schema=SCHEMA,receiver_id=atlas.receiver_id,origin=atlas.origin,tick=atlas.tick,
              revision=atlas.revision,policy=t._json_data(atlas.policy),
              threshold_policy=t._json_data(atlas.threshold_policy),slots=slots)
    return dict(body,sha256=h._digest(body))


def restore_atlas(receiver,payload,*,origin="native"):
    if not isinstance(payload,dict) or set(payload)!={"schema","receiver_id","origin","tick","revision",
                                                       "policy","threshold_policy","slots","sha256"}:
        raise ValueError("invalid atlas envelope")
    body={k:v for k,v in payload.items() if k!="sha256"}
    if (payload["schema"]!=SCHEMA or payload["sha256"]!=h._digest(body)
            or payload["receiver_id"]!=receiver.identity or payload["origin"]!=origin):
        raise ValueError("atlas integrity/origin mismatch")
    slots=[]
    for slot in payload["slots"]:
        entries=[]
        for row in slot:
            raw=dict(row["prototype"])
            raw["chemistry"]=a.ResonanceChemistry(**raw["chemistry"])
            raw["previous_frame"]=h.EventFrame(**raw["previous_frame"])
            entries.append(AtlasEntry(row["entry_id"],Context(**raw),row["radius"],
                t.restore_engram_state(receiver,row["plasticity"],origin=origin),row["evidence_sha"]))
        slots.append(tuple(entries))
    atlas=Atlas(receiver.identity,origin,payload["tick"],payload["revision"],
                AtlasPolicy(**payload["policy"]),t.ThresholdPolicy(**payload["threshold_policy"]),tuple(slots))
    _validate_atlas(receiver,atlas)
    return atlas


@dataclass(frozen=True)
class RecurrentProbe:
    context_sha: str
    atlas_sha: str
    entry_id: str
    first: h.Probe
    continuation: tuple[h.Arm,...]  # same second cue in every arm


@dataclass(frozen=True)
class RecurrentEvidence:
    status: str
    first_status: str
    first_gain: float | None
    continuation_gain: float | None
    continuation_margins: tuple[float,...] | None


def assess_recurrence(receiver,atlas,context,action,read,probe,*,target,continuation_target):
    """Attach both labels only after two actual decisions in each arm.

    The second cue is identical; only recurrent history can differ. This is
    a finite total downstream effect, not proof of an exclusively mapped path.
    """
    expected=retrieve(receiver,atlas,context,action,origin=context.origin)
    if (expected.action is None or read.action is None
            or read.action.identity!=expected.action.identity
            or (read.status,read.entry_id,read.distance,read.gain,read.atlas_sha,read.context_sha)
               !=(expected.status,expected.entry_id,expected.distance,expected.gain,
                  expected.atlas_sha,expected.context_sha)
            or not np.array_equal(probe.first.base.cue,context.cue)
            or probe.context_sha!=context.identity or probe.atlas_sha!=atlas.identity
            or probe.entry_id!=read.entry_id or probe.first.origin!=context.origin
            or probe.first.anchor_sha!=context.anchor_sha):
        raise ValueError("recurrent observation not bound to selected context")
    first=t._level(receiver,action,t.AmplitudeSample(read.gain,probe.first),target,atlas.threshold_policy)
    def out(status,gain=None,margins=None):
        return RecurrentEvidence(status,first.status,first.gain,gain,margins)
    if first.status!="threshold_positive":
        return out("first_window_unqualified")
    arms=(probe.first.base,probe.first.sham,probe.first.plus,probe.first.minus)
    nxt=tuple(probe.continuation)
    if len(nxt)!=4 or nxt[0].identity!=nxt[1].identity:
        return out("continuation_sham_mismatch")
    for prev,after in zip(arms,nxt):
        if (after.start_sha!=prev.end_sha or after.restored_sha!=context.anchor_sha
                or after.vocabulary!=prev.vocabulary
                or len(after.frames)!=len(prev.frames)
                or tuple(f.tick for f in after.frames)!=tuple(range(prev.frames[-1].tick+1,
                    prev.frames[-1].tick+1+len(after.frames)))
                or not np.array_equal(after.cue,nxt[0].cue)):
            return out("unmatched_continuation")
    target=a._int(continuation_target,"continuation target")
    vocab=nxt[0].vocabulary
    if target not in vocab:
        raise ValueError("continuation target not in registered vocabulary")
    pos=vocab.index(target);others=[i for i in range(len(vocab)) if i!=pos]
    margins=tuple(float(x.scores[pos]-np.max(x.scores[others])) for x in nxt)
    gain=margins[2]-margins[0];reverse=margins[3]-margins[0]
    if not all(math.isfinite(x) for x in (*margins,gain,reverse)):
        return out("nonfinite_continuation")
    if any(not any(np.any(f.final_source>=0) for f in x.frames) for x in nxt):
        return out("continuation_eventless",gain,margins)
    if any(any(f.phase!="awake" or f.active_zones!=base.active_zones or
                f.final_source.shape!=base.final_source.shape or
                not np.array_equal(f.final_source,base.final_source)
                for f,base in zip(x.frames,nxt[0].frames)) for x in nxt):
        return out("continuation_event_boundary",gain,margins)
    if gain < -atlas.threshold_policy.protected_slack:
        return out("continuation_harm",gain,margins)
    if gain>=atlas.threshold_policy.min_gain and reverse<=atlas.threshold_policy.protected_slack:
        return out("positive_recurrent_response",gain,margins)
    return out("continuation_retained",gain,margins)
