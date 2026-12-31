"""HMT-4: threshold-adaptive causal observations and local harmonic engrams.

A bounded finite-amplitude experiment, not a surrogate gradient. A confirmed
engram changes a local harmonic gain, not the native synaptic matrices.
Native observations enter through organism/harmonic_threshold_probe.py.
All learning is opt-in; a stored gain is a candidate for a fresh native probe.
"""
from __future__ import annotations

from dataclasses import dataclass, replace, asdict, fields, is_dataclass
import math
import numpy as np

from . import native_causal_resonance as h
from . import adaptive_harmonic_morphogenesis as a

SCHEMA = "hmt4-plane-engram-v1"


@dataclass(frozen=True)
class ThresholdPolicy:
    # Fixed fractions of the already bounded HMT-3 transport. Chemistry
    # determines the admitted prefix, not any target/score.
    levels: tuple[float, ...] = (1/32, 1/16, 1/8, 1/4, 1/2, 1.)
    max_fraction: float = 1.
    max_relative_norm: float = .1
    min_availability: float = .05
    min_gain: float = 1e-4
    protected_slack: float = 1e-6
    min_trials: int = 2
    direction_cos: float = .95
    norm_ratio: float = 1.10
    max_gain_step: float = .5
    max_age_ticks: int = 4096

    def __post_init__(self):
        levels = tuple(a._real(x,"amplitude fraction",h.EPS,1.) for x in self.levels)
        if not 3<=len(levels)<=8 or any(x>=y for x,y in zip(levels,levels[1:])):
            raise ValueError("three to eight strictly increasing sampled fractions required")
        object.__setattr__(self,"levels",levels)
        for key in ("max_fraction","max_relative_norm","min_availability","max_gain_step"):
            object.__setattr__(self,key,a._real(getattr(self,key),key,h.EPS,1.))
        object.__setattr__(self,"min_gain",a._real(self.min_gain,"margin gain",h.EPS))
        object.__setattr__(self,"protected_slack",a._real(self.protected_slack,"retention slack",0.,self.min_gain*.5))
        object.__setattr__(self,"min_trials",a._int(self.min_trials,"independent cases per panel",2))
        object.__setattr__(self,"direction_cos",a._real(self.direction_cos,"direction cosine",.0,1.))
        object.__setattr__(self,"norm_ratio",a._real(self.norm_ratio,"norm ratio",1.))
        object.__setattr__(self,"max_age_ticks",a._int(self.max_age_ticks,"maximum engram age",1))


@dataclass(frozen=True)
class ProbeBudget:
    status: str
    levels: tuple[float,...]
    availability: float
    chemistry_cap: float
    norm_cap: float


def _chemistry(receiver, chemistry, tick):
    if (not isinstance(chemistry,a.ResonanceChemistry)
            or chemistry.owner_id!=receiver.owner or chemistry.zone_ids!=receiver.zones
            or chemistry.tick!=tick):
        raise ValueError("chemistry must belong to this exact receiver and physical boundary")


def plan_amplitudes(receiver,action,chemistry,*,cue_norm,policy=ThresholdPolicy()):
    """Target-free finite search budget: ATP/ADO, ACh/NE and cue norm."""
    h.validate_action(receiver,action)
    _chemistry(receiver,chemistry,action.source_tick)
    cue_norm=a._real(cue_norm,"native cue norm")
    available=float(chemistry.availability[action.module])
    norm=float(np.linalg.norm(action.native_delta))
    norm_cap=min(1.,policy.max_relative_norm*cue_norm/norm)
    cap=min(policy.max_fraction,available*(.5+.5*a._sat(chemistry.ne))*
            (.75+.25*a._sat(chemistry.ach)))
    if not chemistry.awake or available<policy.min_availability or chemistry.ne<=0.:
        return ProbeBudget("chemistry_closed",(),available,0.,norm_cap)
    levels=tuple(x for x in policy.levels if x<=min(cap,norm_cap)
                 and action.scale*x>=h.EPS and norm*x>h.EPS)
    return ProbeBudget("ready" if len(levels)>=3 else "insufficient_amplitude_budget",
                       levels if len(levels)>=3 else (),available,cap,norm_cap)


def scaled_action(receiver, action, fraction):
    h.validate_action(receiver,action)
    f=a._real(fraction,"sampled amplitude fraction",h.EPS,1.)
    q=replace(action,harmonic_delta=a._ro(action.harmonic_delta*f),
              native_delta=a._ro(action.native_delta*f),scale=action.scale*f)
    h.validate_action(receiver,q)
    return q


@dataclass(frozen=True)
class AmplitudeSample:
    fraction: float
    probe: h.Probe


@dataclass(frozen=True)
class Sweep:
    origin: str
    action: h.PlaneAction
    chemistry: a.ResonanceChemistry
    cue_norm: float
    anchor_sha: str
    samples: tuple[AmplitudeSample,...]
    # Explicit status even if no physical arm was launched.
    status: str


@dataclass(frozen=True)
class LevelEvidence:
    fraction: float
    status: str
    margins: tuple[float,...] | None
    local_support: tuple[tuple[int,int],...]  # (relative physical tick, mesh cell)
    onset_kind: str | None
    comparable: bool
    protected_ok: bool

    @property
    def gain(self):
        return None if self.margins is None else self.margins[2]-self.margins[0]


@dataclass(frozen=True)
class SweepEvidence:
    status: str
    levels: tuple[LevelEvidence,...]
    bracket: tuple[float,float,float] | None  # last low, first positive, witness
    confirmed_levels: tuple[float,...]
    vocabulary: tuple[int,...]
    end_tick: int
    evidence_sha: str


def _level(receiver,action,sample,target,policy):
    """Finite boundary effect, distinct from HMT-3's smooth response."""
    probe=sample.probe
    q=scaled_action(receiver,action,sample.fraction)
    # Reuse HMT-3's full-vocabulary, exact sham, rollback, clock and physical
    # delta verification. Its event-boundary verdict deliberately does not
    # attempt to distinguish positive local onsets from unrelated switches.
    r=h.assess_probe(receiver,q,probe,target=target,
        policy=h.CreditPolicy(min_gain=policy.min_gain,protected_slack=policy.protected_slack))
    def out(status,support=(),kind=None,comparable=False,protected=False):
        return LevelEvidence(sample.fraction,status,r.margins,support,kind,comparable,protected)
    if r.margins is None:
        return out(r.status)
    if r.status=="unmapped_zone":
        return out(r.status)
    z=q.zone
    exposed=False
    baseline_local=False
    baseline_event=False
    plus_event=False
    support=[]
    kinds=set()
    for b,p,n in zip(probe.base.frames,probe.plus.frames,probe.minus.frames):
        if (b.phase!="awake" or p.phase!="awake" or n.phase!="awake"):
            return out("not_awake")
        if (b.active_zones!=p.active_zones or b.active_zones!=n.active_zones
                or b.zone_spikes.shape!=p.zone_spikes.shape
                or b.zone_spikes.shape!=n.zone_spikes.shape
                or b.final_source.shape!=p.final_source.shape
                or b.final_source.shape!=n.final_source.shape):
            return out("route_or_shape_boundary")
        if not np.array_equal(b.final_source,n.final_source) or not np.array_equal(b.zone_spikes,n.zone_spikes):
            return out("minus_event_boundary")
        other=np.arange(len(b.zone_spikes))!=z
        if not np.array_equal(b.zone_spikes[other],p.zone_spikes[other]):
            return out("nonlocal_spike_boundary")
        exposed |= z in b.active_zones
        baseline_local |= bool(np.any(b.final_source==z))
        baseline_event |= bool(np.any(b.final_source>=0))
        plus_event |= bool(np.any(p.final_source>=0))
        # Nonlocal deliveries, stealing another zone's cell, losses of prior
        # deliveries and recurrence-only changes are not a local onset.
        changed=b.final_source!=p.final_source
        allowed=(b.final_source<0)&(p.final_source==z)
        if np.any(changed&~allowed):
            return out("nonlocal_event_boundary")
        hits=np.flatnonzero(changed)
        if hits.size:
            if z not in b.active_zones or p.zone_spikes[z]<=0:
                return out("unexposed_onset")
            support.extend((b.tick-action.source_tick,int(c)) for c in hits)
            kinds.add("spike_and_delivery" if b.zone_spikes[z]==0 else "mesh_delivery")
    if not exposed:
        # Protected examples with no exposure may retain performance but
        # cannot establish local safety; reject rather than count them.
        return out("unexposed")
    gain=r.margins[2]-r.margins[0]
    reverse=r.margins[3]-r.margins[0]
    if not math.isfinite(gain) or not math.isfinite(reverse):
        return out("nonfinite_margin")
    safe=baseline_event and plus_event and gain>=-policy.protected_slack
    if baseline_local:
        # Existing local delivery is not onset from a silent/non-delivered
        # state. It may still be a valid protected retention observation.
        return out("already_delivered",tuple(support),None,True,safe)
    if not support:
        if abs(gain)<policy.min_gain and abs(reverse)<policy.min_gain:
            return out("subthreshold",comparable=True,protected=safe)
        return out("gain_without_onset",comparable=True,protected=safe)
    kind=next(iter(kinds)) if len(kinds)==1 else "mixed_delivery"
    if gain<policy.min_gain or reverse>policy.protected_slack:
        return out("onset_without_directional_gain",tuple(support),kind,True,safe)
    return out("threshold_positive",tuple(support),kind,True,safe)


def assess_sweep(receiver,sweep,*,target,policy=ThresholdPolicy()):
    """Revalidate every raw arm; no cached verdicts or cherry-picked levels."""
    if not isinstance(sweep,Sweep) or sweep.origin not in ("native","synthetic"):
        raise ValueError("explicit sweep origin required")
    target=a._int(target,"target")
    h._label(sweep.anchor_sha)
    budget=plan_amplitudes(receiver,sweep.action,sweep.chemistry,
                           cue_norm=sweep.cue_norm,policy=policy)
    samples=tuple(sweep.samples)
    if sweep.status!=budget.status or tuple(s.fraction for s in samples)!=budget.levels:
        raise ValueError("sweep does not contain the complete admitted amplitude ladder")
    if not samples:
        return SweepEvidence(sweep.status,(),None,(),(),sweep.action.source_tick,
                             h._digest(sweep.anchor_sha,sweep.action.identity,sweep.status))
    first=samples[0].probe
    if (abs(float(np.linalg.norm(first.base.cue))-sweep.cue_norm)>
            1e-10*max(1.,sweep.cue_norm)):
        raise ValueError("cue norm budget not bound to observed baseline")
    for s in samples:
        p=s.probe
        if (p.origin!=sweep.origin or p.anchor_sha!=sweep.anchor_sha
                or p.base.identity!=first.base.identity):
            raise ValueError("amplitude arms must share exact baseline/owner/anchor")
    levels=tuple(_level(receiver,sweep.action,s,target,policy) for s in samples)
    digest=h._digest(sweep.origin,sweep.anchor_sha,sweep.action.identity,
        asdict(sweep.chemistry),sweep.cue_norm,target,
        [(s.fraction,s.probe.base.identity,s.probe.sham.identity,
          s.probe.plus.identity,s.probe.minus.identity) for s in samples])
    def out(status,bracket=None,confirmed=()):
        return SweepEvidence(status,levels,bracket,confirmed,first.base.vocabulary,
                             first.base.frames[-1].tick,digest)
    # Need a measured nonzero lower level, at least two adjacent positive
    # levels and nesting of the same delivered support at later samples.
    i=next((i for i,l in enumerate(levels) if l.status!="subthreshold"),len(levels))
    if i==len(levels):
        return out("no_threshold_observed")
    if levels[i].status!="threshold_positive":
        return out("nonlocal_or_adverse_sample")
    if i==0:
        return out("left_censored")
    if i+1==len(levels):
        return out("unconfirmed_onset")
    for x,y in zip(levels[i:],levels[i+1:]):
        if (y.status!="threshold_positive" or y.onset_kind!=x.onset_kind
                or not set(x.local_support).issubset(y.local_support)
                or min(c[0] for c in x.local_support)!=min(c[0] for c in y.local_support)):
            return out("nonpersistent_threshold")
    return out("bracketed_threshold",(levels[i-1].fraction,levels[i].fraction,levels[i+1].fraction),
               tuple(l.fraction for l in levels[i:-1]))


@dataclass(frozen=True)
class LearningCase:
    sweep: Sweep
    target: int

    def __post_init__(self):
        if not isinstance(self.sweep,Sweep):
            raise ValueError("raw sweep required")
        object.__setattr__(self,"target",a._int(self.target,"training target"))


@dataclass(frozen=True)
class PlaneEngram:
    reference: h.PlaneAction
    gain: float
    target: int  # training provenance, NOT an input to reactivation
    learned_tick: int
    evidence_sha: str
    min_observed_gain: float
    confirmations: int


@dataclass(frozen=True)
class PlasticityState:
    receiver_id: str
    origin: str
    tick: int
    revision: int
    slots: tuple[PlaneEngram | None,...]

    @property
    def gains(self):
        return a._ro(np.asarray([0. if e is None else e.gain for e in self.slots]).reshape(h.M,h.P))

    @property
    def identity(self):
        return h._digest(self.receiver_id,self.origin,self.tick,self.revision,
            [None if e is None else (e.reference.identity,e.gain,e.target,e.learned_tick,
              e.evidence_sha,e.min_observed_gain,e.confirmations) for e in self.slots])


def initial_plasticity(receiver,*,tick,origin="native"):
    if not isinstance(receiver,h.HarmonicReceiver) or origin not in ("native","synthetic"):
        raise ValueError("explicit receiver and evidence origin required")
    return PlasticityState(receiver.identity,origin,a._int(tick,"physical tick"),0,(None,)*(h.M*h.P))


def _validate_state(receiver,state):
    if (not isinstance(state,PlasticityState) or state.receiver_id!=receiver.identity
            or state.origin not in ("native","synthetic") or len(state.slots)!=h.M*h.P):
        raise ValueError("invalid or migrated harmonic plasticity state")
    a._int(state.tick,"state tick")
    a._int(state.revision,"state revision")
    entries=[e for e in state.slots if e is not None]
    for i,e in enumerate(state.slots):
        if e is None:
            continue
        if not isinstance(e,PlaneEngram):
            raise ValueError("invalid engram")
        h.validate_action(receiver,e.reference)
        if (i!=h.P*e.reference.module+e.reference.plane or
                not e.reference.source_tick<e.learned_tick<=state.tick):
            raise ValueError("engram address/clock mismatch")
        a._real(e.gain,"engram gain",h.EPS,1.)
        a._int(e.target,"training target")
        a._int(e.confirmations,"confirmations",1)
        a._real(e.min_observed_gain,"observed gain",h.EPS)
        h._label(e.evidence_sha)
    if (sum(e.confirmations for e in entries)!=state.revision or
            (entries and max(e.learned_tick for e in entries)!=state.tick)):
        raise ValueError("engram revision/clock ledger mismatch")


def _covered(x,y,policy):
    if ((x.receiver_id,x.owner,x.module,x.plane,x.zone)!=
            (y.receiver_id,y.owner,y.module,y.plane,y.zone)):
        return False
    for p,q in ((x.harmonic_delta,y.harmonic_delta),(x.native_delta,y.native_delta)):
        n,m=float(np.linalg.norm(p)),float(np.linalg.norm(q))
        if (min(n,m)<=h.EPS or not math.isfinite(n+m)
                or np.dot(p,q)/(n*m)<policy.direction_cos
                or max(n/m,m/n)>policy.norm_ratio):
            return False
    return True


def _step_budget(receiver,action,chemistry,policy):
    if not isinstance(chemistry,a.ResonanceChemistry):
        raise ValueError("explicit consolidation chemistry required")
    _chemistry(receiver,chemistry,chemistry.tick)
    available=float(chemistry.availability[action.module])
    if not chemistry.awake or available<policy.min_availability or chemistry.f_mod<=0. or chemistry.da<=0.:
        return 0.
    # Bounded metaplasticity hypothesis. Never scale to an untested amplitude:
    # the budget determines whether the exact measured jump is affordable.
    return (policy.max_gain_step*available*(.25+.75*a._sat(chemistry.da))*
            (.5+.5*a._sat(chemistry.f_mod))*(1.-.5*a._sat(chemistry.ht)))


@dataclass(frozen=True)
class ConsolidationReceipt:
    status: str
    origin: str
    address: tuple[int,int]
    old_gain: float
    new_gain: float
    step_budget: float
    min_observed_gain: float | None
    evidence_sha: str | None
    state_before: str
    state_after: str
    level_refusals: tuple[tuple[float,str],...]=()


def consolidate(receiver,state,fit,held,protected,confirmation,chemistry,*,
                policy=ThresholdPolicy()):
    """Atomic one-plane plasticity; update only to an actually tested gain.

    Separate held/fresh and protected cases, no source or anchor reuse, no
    interpolation, no target during physical rollouts. Confirmation is a later
    independent source; chemistry belongs to the later consolidation tick.
    Synthetic state cannot authorize native reactivation.
    """
    _validate_state(receiver,state)
    if not isinstance(confirmation,LearningCase):
        raise ValueError("fresh independent confirmation required")
    ref=confirmation.sweep.action
    h.validate_action(receiver,ref)
    index=ref.module*h.P+ref.plane
    old=state.slots[index]
    g0=0. if old is None else old.gain
    address=(ref.module,ref.plane)
    cap=_step_budget(receiver,ref,chemistry,policy)
    refusals=[]
    def refuse(status):
        return state,ConsolidationReceipt(status,state.origin,address,g0,g0,cap,None,None,
                                          state.identity,state.identity,tuple(refusals))
    if chemistry.tick<=state.tick:
        return refuse("stale_consolidation")
    if cap==0.:
        return refuse("plasticity_closed")
    panels=tuple(tuple(p) for p in (fit,held,protected))
    if any(len(p)<policy.min_trials for p in panels):
        return refuse("insufficient_panels")
    rows=sum(panels,())+(confirmation,)
    if any(not isinstance(c,LearningCase) for c in rows):
        raise ValueError("raw learning cases required")
    if any(c.sweep.origin!=state.origin for c in rows):
        return refuse("mixed_origin")
    if (len({c.sweep.anchor_sha for c in rows})!=len(rows)
            or len({c.sweep.action.source_id for c in rows})!=len(rows)
            or any(c.sweep.action.source_tick<=state.tick for c in rows)):
        return refuse("reused_or_stale_evidence")
    if any(not _covered(ref,c.sweep.action,policy) for c in rows):
        return refuse("outside_directional_coverage")
    if old is not None and (not _covered(old.reference,ref,policy) or old.target!=confirmation.target):
        return refuse("engram_conflict")
    learn=panels[0]+panels[1]+(confirmation,)
    if any(c.target!=confirmation.target for c in learn):
        return refuse("unmatched_objective")
    observed=[assess_sweep(receiver,c.sweep,target=c.target,policy=policy) for c in rows]
    if (any(r.end_tick>chemistry.tick for r in observed)
            or any(r.end_tick>=ref.source_tick for r in observed[:-1])):
        return refuse("nonprospective_confirmation")
    if (not observed[-1].vocabulary or any(r.vocabulary!=observed[-1].vocabulary for r in observed)):
        return refuse("unmatched_vocabulary")
    fit_n,held_n=len(panels[0]),len(panels[1])
    learn_e=observed[:fit_n+held_n]+observed[-1:]
    protect_e=observed[fit_n+held_n:-1]
    if any(r.status!="bracketed_threshold" for r in learn_e):
        return refuse("fit_held_or_confirmation_refused")
    common=set.intersection(*(set(r.confirmed_levels) for r in learn_e))
    if not common:
        return refuse("no_common_measured_amplitude")

    def get(row,level):
        return next((e for e in row.levels if e.fraction==level),None)
    def margin(e):
        return None if e is None or not e.comparable or e.margins is None else e.margins[2]

    for gain in sorted(common):
        if abs(gain-g0)>cap:
            refusals.append((gain,"chemical_step_budget"));continue
        L=[get(r,gain) for r in learn_e];P=[get(r,gain) for r in protect_e]
        if any(e is None or not e.protected_ok for e in P):
            refusals.append((gain,"protected_retention"));continue
        if old is not None:
            L0=[get(r,g0) for r in learn_e];P0=[get(r,g0) for r in protect_e]
            if any(margin(e) is None for e in L0+P0):
                refusals.append((gain,"old_gain_not_measured"));continue
            improvement=policy.min_gain if gain>g0 else -policy.protected_slack
            if (any(margin(x)-margin(y)<improvement for x,y in zip(L,L0))
                    or any(margin(x)-margin(y)<-policy.protected_slack for x,y in zip(P,P0))):
                refusals.append((gain,"incumbent_retention"));continue
        observed_gain=min(e.gain for e in L)
        digest=h._digest(state.identity,address,gain,asdict(chemistry),
                         [r.evidence_sha for r in observed],asdict(policy))
        copied=replace(ref,harmonic_delta=a._ro(ref.harmonic_delta),
                       native_delta=a._ro(ref.native_delta))
        entry=PlaneEngram(copied,gain,confirmation.target,chemistry.tick,digest,observed_gain,
                          1 if old is None else old.confirmations+1)
        slots=list(state.slots);slots[index]=entry
        new=PlasticityState(state.receiver_id,state.origin,chemistry.tick,state.revision+1,tuple(slots))
        status="potentiated" if gain>g0 else ("economized" if gain<g0 else "renewed")
        _validate_state(receiver,new)
        return new,ConsolidationReceipt(status,state.origin,address,g0,gain,cap,observed_gain,
                                        digest,state.identity,new.identity,tuple(refusals))
    return refuse("no_safe_measured_update")


@dataclass(frozen=True)
class Reactivation:
    status: str
    action: h.PlaneAction | None
    gain: float
    state_sha: str


def prepare_reactivation(receiver,state,action,chemistry,*,cue_norm,origin="native",
                         policy=ThresholdPolicy()):
    """Target-free, one-plane memory read; never auto-activate production."""
    _validate_state(receiver,state)
    h.validate_action(receiver,action)
    _chemistry(receiver,chemistry,action.source_tick)
    def refuse(status):
        return Reactivation(status,None,0.,state.identity)
    if state.origin!=origin:
        return refuse("mixed_origin")
    if action.source_tick<=state.tick:
        return refuse("stale_reactivation")
    entry=state.slots[action.module*h.P+action.plane]
    if entry is None:
        return refuse("no_engram")
    if action.source_id==entry.reference.source_id:
        return refuse("reused_source")
    if action.source_tick-entry.learned_tick>policy.max_age_ticks:
        return refuse("engram_expired")
    if not _covered(entry.reference,action,policy):
        return refuse("outside_directional_coverage")
    budget=plan_amplitudes(receiver,action,chemistry,cue_norm=cue_norm,policy=policy)
    if entry.gain not in budget.levels:
        return refuse("gain_outside_current_budget")
    return Reactivation("candidate_for_reprobe",scaled_action(receiver,action,entry.gain),
                        entry.gain,state.identity)


def export_engram_state(receiver,state):
    """Small explicit sidecar, no changes to native runtime/checkpoint schema."""
    _validate_state(receiver,state)
    slots=[]
    for e in state.slots:
        if e is None:
            slots.append(None);continue
        q=e.reference
        raw=asdict(q)
        raw["harmonic_delta"]=q.harmonic_delta.tolist()
        raw["native_delta"]=q.native_delta.tolist()
        slots.append(dict(reference=raw,gain=e.gain,target=e.target,learned_tick=e.learned_tick,
                          evidence_sha=e.evidence_sha,min_observed_gain=e.min_observed_gain,
                          confirmations=e.confirmations))
    body=dict(schema=SCHEMA,receiver_id=state.receiver_id,origin=state.origin,
              tick=state.tick,revision=state.revision,slots=slots)
    return dict(body,sha256=h._digest(body))


def restore_engram_state(receiver,payload,*,origin="native"):
    """Fail closed on checksum, origin, receiver and local-address mismatch."""
    if not isinstance(payload,dict) or set(payload)!={"schema","receiver_id","origin","tick","revision","slots","sha256"}:
        raise ValueError("invalid engram snapshot envelope")
    body={k:v for k,v in payload.items() if k!="sha256"}
    if (payload["schema"]!=SCHEMA or payload["sha256"]!=h._digest(body)
            or payload["origin"]!=origin or payload["receiver_id"]!=receiver.identity):
        raise ValueError("engram snapshot integrity/recipient mismatch")
    if not isinstance(payload["slots"],list) or len(payload["slots"])!=h.M*h.P:
        raise ValueError("invalid local snapshot slots")
    slots=[]
    for item in payload["slots"]:
        if item is None:
            slots.append(None);continue
        if not isinstance(item,dict) or "reference" not in item:
            raise ValueError("invalid engram entry")
        fields=dict(item);raw=dict(fields.pop("reference"))
        for k,shape in (("harmonic_delta",(2,)),("native_delta",(h.DIM,))):
            raw[k]=h._array(raw[k],shape)
        slots.append(PlaneEngram(h.PlaneAction(**raw),**fields))
    state=PlasticityState(receiver.identity,origin,payload["tick"],payload["revision"],tuple(slots))
    _validate_state(receiver,state)
    return state

SWEEP_SCHEMA = "hmt4-amplitude-sweep-v1"


def _json_data(value):
    """Own canonical data without copying via dataclasses.asdict first."""
    if isinstance(value,np.ndarray):
        return value.tolist()
    if is_dataclass(value):
        return {f.name:_json_data(getattr(value,f.name)) for f in fields(value)}
    if isinstance(value,(tuple,list)):
        return [_json_data(x) for x in value]
    if isinstance(value,np.generic):
        return value.item()
    return value


def _check_schedule(receiver,sweep,policy):
    if sweep.origin not in ("native","synthetic"):
        raise ValueError("invalid evidence origin")
    plan=plan_amplitudes(receiver,sweep.action,sweep.chemistry,
                         cue_norm=sweep.cue_norm,policy=policy)
    if sweep.status!=plan.status or tuple(s.fraction for s in sweep.samples)!=plan.levels:
        raise ValueError("incomplete raw amplitude schedule")


def export_sweep_receipt(receiver,sweep,*,policy=ThresholdPolicy()):
    """Lossless portable raw evidence (full scores/tags, no target).

    Can be larger than an engram snapshot; opt in only at research
    boundaries. The checksum verifies integrity, not external authenticity.
    """
    if not isinstance(sweep,Sweep):
        raise ValueError("raw sweep required")
    _check_schedule(receiver,sweep,policy)
    body=dict(schema=SWEEP_SCHEMA,policy=_json_data(policy),sweep=_json_data(sweep))
    return dict(body,sha256=h._digest(body))


def restore_sweep_receipt(receiver,payload,*,origin="native"):
    """Read owned evidence and its original sampling policy; score separately."""
    if not isinstance(payload,dict) or set(payload)!={"schema","policy","sweep","sha256"}:
        raise ValueError("invalid sweep receipt envelope")
    body={k:v for k,v in payload.items() if k!="sha256"}
    if payload["schema"]!=SWEEP_SCHEMA or payload["sha256"]!=h._digest(body):
        raise ValueError("raw sweep integrity mismatch")
    raw=dict(payload["sweep"])
    if raw.get("origin")!=origin:
        raise ValueError("raw sweep origin mismatch")
    policy=ThresholdPolicy(**payload["policy"])
    action=dict(raw.pop("action"))
    action["harmonic_delta"]=h._array(action["harmonic_delta"],(2,))
    action["native_delta"]=h._array(action["native_delta"],(h.DIM,))
    q=h.PlaneAction(**action)
    chem=a.ResonanceChemistry(**raw.pop("chemistry"))
    samples=[]
    for row in raw.pop("samples"):
        pd=dict(row["probe"])
        for arm in ("base","sham","plus","minus"):
            ad=dict(pd[arm])
            ad["frames"]=tuple(h.EventFrame(**f) for f in ad["frames"])
            pd[arm]=h.Arm(**ad)
        samples.append(AmplitudeSample(row["fraction"],h.Probe(**pd)))
    sweep=Sweep(action=q,chemistry=chem,samples=tuple(samples),**raw)
    _check_schedule(receiver,sweep,policy)
    return sweep,policy
