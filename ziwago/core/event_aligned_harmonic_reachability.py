"""HMT11: event-aligned fixed-window reachability, distinct from skill learning.

The executed HMT2 direction, HMT10 FP32 ladder and HMT4 chemistry are fixed
before scores. Compare identical sustained inputs over native dwell horizons;
bound norm × dwell, verify exact shared physical prefixes, and distinguish
natural recovery, recurrence-only, local temporal advance and nonlocal changes.
Temporal onset evidence is NOT an HMT4 engram or HMT9 skill.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from . import precision_harmonic_morphogenesis as d

s,a,h,t=d.s,d.a,d.h,d.t
ARM_NAMES=("base","sham","plus","minus")
COMPARATOR_FIELDS=("supra_count","qualifying_count","other_supra_blocker_count",
                   "metabolic_blocked_supra_count","nonfinite_count")


@dataclass(frozen=True)
class Policy:
    horizons: tuple[int,...]=(1,4,8)
    max_work_ticks: int=156
    max_integrated_relative_norm: float=.1

    def __post_init__(self):
        seq=tuple(a._int(v,"fixed dwell horizon",1) for v in self.horizons)
        if not 2<=len(seq)<=4 or seq[0]!=1 or tuple(sorted(set(seq)))!=seq or any(v not in (1,2,4,8) for v in seq):
            raise ValueError("fixed horizons must start at 1 and be a subset of 1/2/4/8")
        object.__setattr__(self,"horizons",seq)
        cap=a._int(self.max_work_ticks,"maximum total physical ticks",1)
        if cap>180:raise ValueError("bounded temporal experiment")
        object.__setattr__(self,"max_work_ticks",cap)
        object.__setattr__(self,"max_integrated_relative_norm",a._real(
            self.max_integrated_relative_norm,"integrated relative norm",h.EPS,.1))


@dataclass(frozen=True)
class Plan:
    precision: d.Plan
    policy: Policy
    status: str
    physical_ticks: int
    integrated_norm: float

    @property
    def identity(self):
        return h._digest("hmt11-plan-v1",self.precision.identity,asdict(self.policy),
                         self.status,self.physical_ticks,self.integrated_norm)


def propose(receiver,bank,boundary,*,policy=Policy()):
    if not isinstance(policy,Policy):raise ValueError("explicit temporal policy required")
    # Three complete precommitted levels; never choose a promising horizon/dose
    # after seeing any physical arm.
    p=d.propose(receiver,bank,boundary,policy=d.Policy(max_probe_ticks=12))
    if p.selected is None:return Plan(p,policy,"no_complete_fp32_ladder",0,0.)
    q=p.selected
    work=4*len(q.levels)*sum(policy.horizons)
    integrated=policy.horizons[-1]*q.levels[-1]*float(
        np.linalg.norm(q.action.native_delta)/np.linalg.norm(boundary.initial.cue))
    status=("work_budget_refused" if work>policy.max_work_ticks else
            "integrated_norm_refused" if integrated>policy.max_integrated_relative_norm else "ready")
    return Plan(p,policy,status,work,integrated)


@dataclass(frozen=True)
class ChemicalFrame:
    """Exact raw Mesh chemical inputs (physical snapshot, not inferred pools)."""
    tick: int
    phase: str
    global_state: tuple[tuple[str,float],...]
    zone_state: np.ndarray
    references: tuple[tuple[str,float],...]
    phasic_enabled: bool
    zone_dtype: str|None=None

    def __post_init__(self):
        object.__setattr__(self,"tick",a._int(self.tick,"chemical tick"))
        h._label(self.phase)
        for key in ("global_state","references"):
            vals=tuple(getattr(self,key))
            if len({k for k,_ in vals})!=len(vals):raise ValueError("duplicate chemical key")
            vals=tuple(sorted((h._label(k),float(v)) for k,v in vals))
            if any(not np.isfinite(v) for _,v in vals):raise ValueError("nonfinite chemical observation")
            object.__setattr__(self,key,vals)
        p=np.asarray(self.zone_state)
        if (p.ndim!=2 or p.shape[1]!=3 or p.dtype not in (np.dtype("float32"),np.dtype("float64"))
            or not np.isfinite(p).all() or np.any((p[:,:2]<0)|(p[:,:2]>1))):
            raise ValueError("complete native zonal chemical pools required")
        if self.zone_dtype is not None and self.zone_dtype!=p.dtype.str:
            raise ValueError("chemical pool dtype mismatch")
        object.__setattr__(self,"zone_dtype",p.dtype.str)
        object.__setattr__(self,"zone_state",a._ro(p))
        if type(self.phasic_enabled) is not bool:raise ValueError("explicit phasic state")

    @property
    def identity(self):
        # Match HMT3 capture_frame's exact native bytes including pool dtype.
        return h._digest(self.phase,dict(self.global_state),self.zone_state,dict(self.references),self.phasic_enabled)

    def admits(self,zone,fraction,threshold):
        v=dict(self.global_state)
        if "ach" not in v or "ne" not in v:raise ValueError("missing applied ACh/NE")
        available=float(self.zone_state[zone,0])*(1.-float(self.zone_state[zone,1]))
        cap=min(threshold.max_fraction,available*(.5+.5*a._sat(v["ne"]))*(.75+.25*a._sat(v["ach"])))
        return (self.phase=="awake" and v["ne"]>0 and available>=threshold.min_availability and fraction<=cap)


@dataclass(frozen=True)
class Comparator:
    zone: int
    tick: int
    status: str  # observed / missing / invalid
    counts: tuple[int,...]=()

    def __post_init__(self):
        object.__setattr__(self,"zone",a._int(self.zone,"comparator zone"))
        object.__setattr__(self,"tick",a._int(self.tick,"comparator tick"))
        if self.status not in ("observed","missing","invalid"):raise ValueError("explicit comparator status")
        counts=tuple(a._int(n,"comparator count") for n in self.counts)
        if len(counts)!=(len(COMPARATOR_FIELDS) if self.status=="observed" else 0):
            raise ValueError("invalid comparator count layout")
        object.__setattr__(self,"counts",counts)

    def validate(self,frame):
        if self.tick!=frame.tick or self.zone not in frame.active_zones:raise ValueError("stale comparator")
        if self.status!="observed":return
        supra,q,o,m,nonfinite=self.counts
        if (nonfinite or supra>len(frame.final_source) or q+o>supra or m>supra
            or (frame.zone_spikes[self.zone]==0 and q+o!=supra)):
            raise ValueError("inconsistent native comparator counts")

    def diagnose(self,frame):
        self.validate(frame)
        status=frame.status(self.zone)
        if status=="delivered":return "delivered"
        if status=="not_delivered":return "spike_not_delivered"
        if self.status!="observed":return self.status+"_comparator"
        supra,q,o,m,_=self.counts
        if supra==0:return "subthreshold"
        if m and q:return "mixed_metabolic_refractory_candidates"
        if m:return "metabolic_supra_blocked"
        if o:return "other_supra_blocker"
        if q:return "refractory_expiry_candidate"
        return "unclassified_supra"


@dataclass(frozen=True)
class TickEvidence:
    frame_sha: str
    chemistry: ChemicalFrame
    comparators: tuple[Comparator,...]

    @property
    def identity(self):
        return h._digest(self.frame_sha,self.chemistry.tick,self.chemistry.identity,
                         [asdict(c) for c in self.comparators])

    def validate(self,frame):
        if (self.frame_sha!=frame.identity or self.chemistry.tick!=frame.tick
            or self.chemistry.identity!=frame.chemistry_sha or self.chemistry.phase!=frame.phase
            or len(self.chemistry.zone_state)!=len(frame.zone_spikes)
            or tuple(c.zone for c in self.comparators)!=frame.active_zones):
            raise ValueError("telemetry detached from its physical frame")
        for c in self.comparators:c.validate(frame)

    def diagnose(self,frame,zone):
        self.validate(frame)
        return next((c.diagnose(frame) for c in self.comparators if c.zone==zone),"unexposed")


@dataclass(frozen=True)
class Window:
    horizon: int
    sweep: t.Sweep
    # [amplitude][arm][physical tick], exact chronological layout
    telemetry: tuple[tuple[tuple[TickEvidence,...],...],...]


@dataclass(frozen=True)
class Observation:
    plan_sha: str
    origin: str
    windows: tuple[Window,...]


@dataclass(frozen=True)
class Timing:
    fraction: float
    status: str
    # First actual local delivery relative to the common boundary (None=censored).
    first_local: tuple[int|None,...]
    first_any: tuple[int|None,...]
    local_deliveries: tuple[int,...]
    local_spikes: tuple[int,...]
    # (mesh cell, first plus tick, first base tick or None)
    advances: tuple[tuple[int,int,int|None],...]
    observed_prefix_credit: int
    chemistry_ok: bool
    winners: tuple[int,...]
    max_logit_difference: float
    base_diagnostics: tuple[str,...]


def _arms(probe):
    return tuple(getattr(probe,x) for x in ARM_NAMES)


def _first(mask):
    return next((i+1 for i,m in enumerate(mask) if np.any(m)),None)


def _metrics(receiver,boundary,plane,sample,telemetry,threshold):
    probe=sample.probe;arms=_arms(probe);z=plane.action.zone
    frames=[w.frames for w in arms]
    masks=[np.stack([f.final_source==z for f in seq]) for seq in frames]
    first=tuple(_first(m) for m in masks)
    any_first=tuple(_first([f.final_source>=0 for f in seq]) for seq in frames)
    total=tuple(int(np.count_nonzero(m)) for m in masks)
    spikes=tuple(sum(int(f.zone_spikes[z]) for f in seq) for seq in frames)
    winners=tuple(w.vocabulary[int(np.argmax(w.scores))] for w in arms)
    maxdiff=max(float(np.max(np.abs(w.scores-arms[0].scores))) for w in arms[2:])
    diag=tuple(e.diagnose(f,z) for e,f in zip(telemetry[0],frames[0]))
    chem_ok=all(e.chemistry.admits(z,sample.fraction,threshold) for seq in telemetry for e in seq)
    def out(status,adv=(),credit=0):
        return Timing(sample.fraction,status,first,any_first,total,spikes,adv,credit,chem_ok,winners,maxdiff,diag)
    if not chem_ok:return out("in_window_chemistry_refused")
    for row in zip(*frames):
        base,sham,plus,minus=row
        if any(f.phase!="awake" or f.active_zones!=base.active_zones or
               f.final_source.shape!=base.final_source.shape or f.zone_spikes.shape!=base.zone_spikes.shape for f in row):
            return out("route_or_phase_boundary")
        other=np.arange(len(base.zone_spikes))!=z
        if not np.array_equal(base.zone_spikes[other],plus.zone_spikes[other]):
            return out("nonlocal_spike_boundary")
        # No event source stealing, no changes to negative-source dynamics
        # unless the destination really became (or was) this local zone.
        changed=base.final_source!=plus.final_source
        local=((base.final_source==z)&(plus.final_source<0))|((base.final_source<0)&(plus.final_source==z))
        if np.any(changed&~local):return out("nonlocal_mesh_boundary")
        # Strict HMT4-style reverse control: negative arm must reproduce
        # baseline event times and spike counts, not merely final counts.
        if (not np.array_equal(base.final_source,minus.final_source) or
            not np.array_equal(base.zone_spikes,minus.zone_spikes)):
            return out("reverse_event_boundary")
    if all(v is None for v in any_first):return out("no_zonal_reachability")
    if first[0] is None and first[2] is None:return out("local_delivery_unreached")
    diff=np.cumsum(masks[2].astype(int)-masks[0].astype(int),axis=0)
    # No temporal debt: earlier delivery cannot be purchased by deleting a
    # different cell or losing total local delivery by end of fixed window.
    if np.any(diff<0):return out("local_temporal_retention_refused")
    advances=[]
    for cell in range(masks[0].shape[1]):
        p=_first(masks[2][:,cell]);b=_first(masks[0][:,cell])
        if p is not None and (b is None or p<b):advances.append((cell,p,b))
    if advances:
        return out("local_temporal_advance",tuple(advances),int(diff.sum()))
    if np.any(diff>0):return out("local_extra_delivery_no_first_advance")
    return out("natural_recovery_no_timing_effect")


def _validate(receiver,bank,boundary,plan,obs):
    expected=propose(receiver,bank,boundary,policy=plan.policy)
    if plan.identity!=expected.identity or plan.status!="ready" or obs.plan_sha!=plan.identity:
        raise ValueError("unmatched precommitted temporal plan")
    if obs.origin!=bank.atlas.origin or tuple(w.horizon for w in obs.windows)!=plan.policy.horizons:
        raise ValueError("complete same-origin horizon schedule required")
    plane=plan.precision.selected;threshold=plan.precision.threshold
    all_starts=set();prefix_ok=True;results=[];previous=None
    for window in obs.windows:
        sw=window.sweep
        d._check_sweep(receiver,boundary,plane,threshold,sw,obs.origin)
        if len(window.telemetry)!=len(sw.samples):raise ValueError("incomplete amplitude telemetry")
        base_signature=None;row_results=[]
        for i,(sample,telemetry) in enumerate(zip(sw.samples,window.telemetry)):
            pr=sample.probe;arms=_arms(pr);q=t.scaled_action(receiver,plane.action,sample.fraction)
            if (pr.origin!=obs.origin or pr.receiver_id!=receiver.identity or pr.action_id!=q.identity
                or pr.anchor_sha!=boundary.anchor or pr.anchor_tick!=boundary.post.tick or len(telemetry)!=4):
                raise ValueError("unmatched physical arm provenance")
            tol=max(h.EPS,1e-4*float(np.linalg.norm(q.native_delta)))
            if (np.linalg.norm(arms[2].cue-arms[0].cue-q.native_delta)>tol or
                np.linalg.norm(arms[3].cue-arms[0].cue+q.native_delta)>tol):
                raise ValueError("unrealized temporal intervention")
            realized=window.horizon*max(float(np.linalg.norm(w.cue-arms[0].cue)) for w in arms[2:])/float(np.linalg.norm(arms[0].cue))
            if realized>plan.policy.max_integrated_relative_norm:
                raise ValueError("realized integrated exposure exceeds budget")
            signatures=[]
            for arm,trace in zip(arms,telemetry):
                all_starts.add(arm.start_sha)
                if (arm.restored_sha!=boundary.anchor or arm.vocabulary!=boundary.vocabulary
                    or tuple(f.tick for f in arm.frames)!=tuple(range(boundary.post.tick+1,boundary.post.tick+window.horizon+1))
                    or len(trace)!=window.horizon):
                    raise ValueError("nonconsecutive physical clock or rollback mismatch")
                for e,f in zip(trace,arm.frames):e.validate(f)
                signatures.append((arm.identity,tuple(e.identity for e in trace)))
            if signatures[0]!=signatures[1]:raise ValueError("sham diverged")
            if base_signature is not None and signatures[0]!=base_signature:
                raise ValueError("cross-amplitude baseline diverged")
            base_signature=signatures[0]
            if previous is not None:
                last=previous.sweep.samples[i].probe
                for j,(old,new) in enumerate(zip(_arms(last),arms)):
                    if tuple(f.identity for f in old.frames)!=tuple(f.identity for f in new.frames[:previous.horizon]):
                        prefix_ok=False
                    oldtrace=previous.telemetry[i][j]
                    # 1-tick native present explicitly does not expose
                    # comparator diagnostics; chemistry must still match.
                    for e,v in zip(oldtrace,telemetry[j]):
                        if e.chemistry.identity!=v.chemistry.identity or (
                            previous.horizon>1 and e.identity!=v.identity):prefix_ok=False
            row_results.append(_metrics(receiver,boundary,plane,sample,telemetry,threshold))
        results.append(tuple(row_results));previous=window
    if len(all_starts)!=1:raise ValueError("horizons must share one exact evaluation start")
    return prefix_ok,tuple(results)


@dataclass(frozen=True)
class TemporalObjective:
    horizon: int
    target: int
    status: str
    bracket: tuple[float,float,float]|None
    confirmed_levels: tuple[float,...]
    hmt4_status: str
    margins: tuple[tuple[float,...],...]


@dataclass(frozen=True)
class Evaluation:
    status: str
    prefix_exact: bool
    timing: tuple[tuple[Timing,...],...]
    objectives: tuple[TemporalObjective,...]
    evidence_sha: str


def assess(receiver,bank,boundary,plan,obs):
    """No objective enters planning/rollout; score observed non-EOS winners now.

    A bracket needs a measured low dose, two adjacent persistent local advances,
    positive full-vocab margin and no reverse gain. This is a new temporal
    hypothesis only; existing HMT4 qualification is reported separately.
    """
    prefix,timings=_validate(receiver,bank,boundary,plan,obs)
    threshold=plan.precision.threshold
    outcomes=[]
    if prefix:
        for window,rows in zip(obs.windows,timings):
            winners=sorted({r.winners[2] for r in rows}-{boundary.eos})
            for target in winners:
                native=t.assess_sweep(receiver,window.sweep,target=target,policy=threshold)
                margins=[];statuses=[]
                for sample,r in zip(window.sweep.samples,rows):
                    q=t.scaled_action(receiver,window.sweep.action,sample.fraction)
                    v=h.assess_probe(receiver,q,sample.probe,target=target,
                        policy=h.CreditPolicy(min_gain=threshold.min_gain,protected_slack=threshold.protected_slack))
                    # Raw validation above must already establish all mandatory
                    # HMT3 measurement invariants. No score proxy.
                    if v.margins is None:raise ValueError("invalid full-vocabulary margin")
                    m=v.margins;margins.append(m)
                    gain=m[2]-m[0];reverse=m[3]-m[0]
                    if (r.status=="local_temporal_advance" and gain>=threshold.min_gain
                        and reverse<=threshold.protected_slack and r.winners[2]==target):
                        statuses.append("positive")
                    elif (r.status in ("no_zonal_reachability","local_delivery_unreached","natural_recovery_no_timing_effect")
                          and abs(gain)<threshold.min_gain and abs(reverse)<threshold.min_gain):
                        statuses.append("low")
                    else:statuses.append("refused")
                first=next((i for i,v in enumerate(statuses) if v!="low"),len(statuses))
                status="no_temporal_threshold";bracket=None;confirmed=()
                if first<len(rows):
                    if statuses[first]!="positive":status="adverse_or_unqualified_response"
                    elif first==0:status="left_censored"
                    elif first==len(rows)-1:status="unconfirmed_advance"
                    elif any(v!="positive" for v in statuses[first:]):status="nonpersistent_advance"
                    else:
                        # Same cells, no later positive onset at higher dose.
                        supported=True
                        for earlier,later in zip(rows[first:],rows[first+1:]):
                            nxt={cell:tick for cell,tick,_ in later.advances}
                            if any(cell not in nxt or nxt[cell]>tick for cell,tick,_ in earlier.advances):
                                supported=False
                        if supported:
                            status="bracketed_temporal_hypothesis"
                            bracket=tuple(rows[i].fraction for i in (first-1,first,first+1))
                            confirmed=tuple(r.fraction for r in rows[first:-1])
                        else:status="nonpersistent_advance_support"
                outcomes.append(TemporalObjective(window.horizon,target,status,bracket,confirmed,native.status,
                                                   tuple(margins)))
    status=("cross_horizon_prefix_mismatch" if not prefix else
            "temporal_hypothesis_only" if any(q.status=="bracketed_temporal_hypothesis" for q in outcomes)
            else "no_qualified_temporal_hypothesis")
    digest=h._digest(plan.identity,obs.origin,[[[a.identity for a in _arms(sample.probe)]
                      for sample in window.sweep.samples] for window in obs.windows],
                      [[[e.identity for trace in tel for e in trace] for tel in w.telemetry] for w in obs.windows],
                      [asdict(v) for v in outcomes],prefix)
    return Evaluation(status,prefix,timings,tuple(outcomes),digest)
