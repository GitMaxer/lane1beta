"""HMT12: equal-dose pulse phase contrast on the executed harmonic plane.

The stimulus is scheduled at the physical input seam, not at a decoder logit.
Source tags and actual per-zone spike occupancy must match across every arm.
Signed Mesh amplitude on local, other-zonal and recurrent support is measured
separately. This identifies a controlled cue effect, NOT Mesh-only mediation,
a synaptic gradient, local spike onset, or an acquired language skill.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import numpy as np
from . import event_aligned_harmonic_reachability as r

s,a,h,t,d=r.s,r.a,r.h,r.t,r.d
HORIZON=8
# Registered using the independent HMT11 recovery trace, not current scores.
PULSES=((1,4),(3,6))  # equal exposure count, early versus expected delivery
WORK=4*3*len(PULSES)*HORIZON
CURVATURE=.25
LOCAL_ZONAL_ENERGY=.8
MIN_LOCAL_RELATIVE_NORM=1e-5
MAX_PRE_EVENT_RATIO=.1
MIN_PHASE_RATIO=1.2


@dataclass(frozen=True)
class Policy:
    max_work_ticks:int=WORK
    max_integrated_relative_norm:float=.1

    def __post_init__(self):
        n=a._int(self.max_work_ticks,"bounded pulse experiment",1)
        if n>WORK:raise ValueError("pulse experiment work cap")
        object.__setattr__(self,"max_work_ticks",n)
        object.__setattr__(self,"max_integrated_relative_norm",a._real(
            self.max_integrated_relative_norm,"integrated norm",h.EPS,.1))


@dataclass(frozen=True)
class Lock:
    address:tuple[int,int]
    levels:tuple[float,...]

    def __post_init__(self):
        addr=tuple(a._int(v,"locked plane address") for v in self.address)
        if len(addr)!=2 or addr[0]>=h.M or addr[1]>=h.P:raise ValueError("locked plane address")
        levels=tuple(a._real(v,"locked fraction",h.EPS,1.) for v in self.levels)
        if len(levels)!=3 or tuple(sorted(set(levels)))!=levels:raise ValueError("locked three-level ladder")
        object.__setattr__(self,"address",addr);object.__setattr__(self,"levels",levels)


@dataclass(frozen=True)
class Plan:
    precision:d.Plan
    plane:d.Plane|None
    policy:Policy
    lock:Lock|None
    status:str
    work_ticks:int
    integrated_norm:float

    @property
    def identity(self):
        return h._digest("hmt12-pulses-v1",self.precision.identity,
            None if self.plane is None else self.plane.identity,asdict(self.policy),
            None if self.lock is None else asdict(self.lock),self.status,self.work_ticks,
            self.integrated_norm,HORIZON,PULSES)

    @property
    def threshold(self):
        return None if self.plane is None or not self.plane.levels else replace(
            self.precision.base_policy,levels=self.plane.levels)


def propose(receiver,bank,boundary,*,policy=Policy(),lock=None):
    if not isinstance(policy,Policy) or (lock is not None and not isinstance(lock,Lock)):
        raise ValueError("explicit pulse policy/lock")
    p=d.propose(receiver,bank,boundary,policy=d.Policy(max_probe_ticks=12))
    q=p.selected
    if lock is not None:
        q=d.locked_plane(receiver,bank,boundary,lock.address,
                        replace(p.base_policy,levels=lock.levels),policy=p.policy)
        if bank.atlas.slots[lock.address[0]*h.P+lock.address[1]]:q=None
    if q is None or q.status!="ready" or len(q.levels)!=3:
        return Plan(p,q,policy,lock,"no_complete_locked_ladder" if lock else "no_complete_fp32_ladder",0,0.)
    exposure=len(PULSES[0])*q.levels[-1]*float(np.linalg.norm(q.action.native_delta)/np.linalg.norm(boundary.initial.cue))
    status=("work_budget_refused" if WORK>policy.max_work_ticks else
            "integrated_norm_refused" if exposure>policy.max_integrated_relative_norm else "ready")
    return Plan(p,q,policy,lock,status,WORK,exposure)


@dataclass(frozen=True)
class PhysicalTick:
    """Raw physical arrays, not merely aggregate spike counts or a cached verdict."""
    telemetry:r.TickEvidence
    spikes:np.ndarray  # [zone,1,cell]
    weights:np.ndarray
    router:np.ndarray
    dtypes:tuple[str,...]  # spikes, weights, router, final source, activity

    def __post_init__(self):
        types=tuple(self.dtypes)
        if len(types)!=5:raise ValueError("raw native dtype layout")
        for key,dt in zip(("spikes","weights","router"),types):
            x=np.asarray(getattr(self,key))
            if x.dtype.str!=dt or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
                raise ValueError("raw finite native evidence required")
            object.__setattr__(self,key,a._ro(x))
        if np.dtype(types[3]).kind not in "iu" or np.dtype(types[4]).kind!="f":
            raise ValueError("raw source/activity dtype")
        object.__setattr__(self,"dtypes",types)

    def validate(self,frame):
        self.telemetry.validate(frame)
        if (self.spikes.ndim!=3 or self.spikes.shape[:2]!=(len(frame.zone_spikes),1)
            or self.weights.shape!=frame.zone_spikes.shape or self.router.shape!=(1,h.DIM)
            or not np.array_equal(np.count_nonzero(self.spikes,axis=(1,2)),frame.zone_spikes)):
            raise ValueError("raw per-cell spikes not bound to physical frame")
        tags=frame.final_source.astype(self.dtypes[3])[None,:]
        activity=frame.activity.astype(self.dtypes[4])[None,:]
        if (not np.array_equal(tags[0],frame.final_source) or not np.array_equal(activity[0],frame.activity)
            or h._digest(self.spikes,self.weights,tags,activity,self.router,frame.chemistry_sha)!=frame.observed_sha):
            raise ValueError("raw physical frame digest mismatch")

    @property
    def identity(self):
        return h._digest(self.telemetry.identity,self.spikes,self.weights,self.router,self.dtypes)


@dataclass(frozen=True)
class PulseArm:
    arm:h.Arm  # *unchanged* outer SLL cue, not pulse amplitude
    sent:np.ndarray  # actual FP32 cue at each native tick seam, converted losslessly
    physical:tuple[PhysicalTick,...]

    def __post_init__(self):
        x=h._array(self.sent,(HORIZON,h.DIM))
        if not np.array_equal(x,x.astype(np.float32).astype(np.float64)):
            raise ValueError("actual FP32 tick input receipt required")
        object.__setattr__(self,"sent",x)
        object.__setattr__(self,"physical",tuple(self.physical))

    @property
    def identity(self):
        return h._digest(self.arm.identity,self.sent,[v.identity for v in self.physical])


@dataclass(frozen=True)
class Level:
    fraction:float
    arms:tuple[PulseArm,...]


@dataclass(frozen=True)
class Phase:
    pulses:tuple[int,...]
    levels:tuple[Level,...]


@dataclass(frozen=True)
class Observation:
    plan_sha:str
    origin:str
    phases:tuple[Phase,...]


def _validate(receiver,bank,b,plan,obs):
    expected=propose(receiver,bank,b,policy=plan.policy,lock=plan.lock)
    if (expected.identity!=plan.identity or plan.status!="ready" or obs.plan_sha!=plan.identity
        or obs.origin!=bank.atlas.origin or tuple(p.pulses for p in obs.phases)!=PULSES):
        raise ValueError("unmatched precommitted equal-dose schedule")
    common=None;starts=set();base=b.initial.cue;norm=float(np.linalg.norm(base));q=plan.plane.action
    for phase in obs.phases:
        if tuple(l.fraction for l in phase.levels)!=plan.plane.levels:raise ValueError("incomplete amplitude ladder")
        for level in phase.levels:
            if len(level.arms)!=4:raise ValueError("complete signed/sham arms required")
            scaled=t.scaled_action(receiver,q,level.fraction)
            tol=max(h.EPS,1e-4*float(np.linalg.norm(scaled.native_delta)))
            if level.arms[0].identity!=level.arms[1].identity:raise ValueError("sham mismatch")
            if common is not None and common.identity!=level.arms[0].identity:raise ValueError("cross-phase/amplitude baseline mismatch")
            common=level.arms[0]
            for w,sign in zip(level.arms,(0,0,1,-1)):
                arm=w.arm;starts.add(arm.start_sha)
                if (arm.restored_sha!=b.anchor or arm.vocabulary!=b.vocabulary
                    or not np.array_equal(arm.cue,base) or len(w.physical)!=HORIZON
                    or tuple(f.tick for f in arm.frames)!=tuple(range(b.post.tick+1,b.post.tick+HORIZON+1))):
                    raise ValueError("outer cue, physical clock, vocabulary or rollback mismatch")
                dose=0.
                for i,(sent,raw,f) in enumerate(zip(w.sent,w.physical,arm.frames),1):
                    raw.validate(f)
                    if (f.final_source.shape!=b.frame.final_source.shape or f.zone_spikes.shape!=b.frame.zone_spikes.shape):
                        raise ValueError("native population geometry changed")
                    change=sent-base
                    if sign and i in phase.pulses:
                        if (np.linalg.norm(change-sign*scaled.native_delta)>tol or not np.any(change)
                            or not np.array_equal(sent,w.sent[phase.pulses[0]-1])):
                            raise ValueError("unrealized signed pulse")
                    elif not np.array_equal(sent,base):raise ValueError("off-schedule physical input")
                    dose+=float(np.linalg.norm(change))/norm
                    if i<phase.pulses[0] and (f.identity!=common.arm.frames[i-1].identity or
                         raw.identity!=common.physical[i-1].identity):
                        raise ValueError("pre-pulse physical prefix mismatch")
                if dose>plan.policy.max_integrated_relative_norm:raise ValueError("realized integrated dose exceeds cap")
    if len(starts)!=1:raise ValueError("pulse schedules must share one exact evaluation start")
    # Match the actual cue bytes between phases for each sign, not just planned norm.
    for early,aligned in zip(*[p.levels for p in obs.phases]):
        for w,v in zip(early.arms,aligned.arms):
            if not np.array_equal(w.sent[np.array(PULSES[0])-1],v.sent[np.array(PULSES[1])-1]):
                raise ValueError("unmatched actual pulse dose")


@dataclass(frozen=True)
class Amplitude:
    status:str
    topology_exact:bool
    chemistry_ok:bool
    event_ticks:tuple[int,...]
    pulse_event_ticks:tuple[int,...]
    local_odd_norm:float
    other_zonal_odd_norm:float
    recurrent_odd_norm:float
    local_even_norm:float
    other_zonal_even_norm:float
    recurrent_even_norm:float
    local_zonal_energy:float
    local_relative_norm:float
    pre_event_ratio:float|None
    dose:tuple[float,float]
    local_per_dose:float
    logit_delta:float
    winners:tuple[int,...]


def _measure(level,pulses,zone,threshold):
    arms=tuple(w.arm for w in level.arms);base,_,plus,minus=arms
    topology=True
    for i,fs in enumerate(zip(*(w.frames for w in arms))):
        f=fs[0];bits=level.arms[0].physical[i].spikes!=0
        for w,g in zip(level.arms[1:],fs[1:]):
            topology &= bool(g.phase==f.phase=="awake" and g.active_zones==f.active_zones
                and g.final_source.shape==f.final_source.shape and np.array_equal(g.final_source,f.final_source)
                and np.array_equal(g.zone_spikes,f.zone_spikes)
                and np.array_equal(w.physical[i].spikes!=0,bits))
    chemistry=all(w.physical[k-1].telemetry.chemistry.admits(zone,level.fraction,threshold)
                  for w in level.arms for k in pulses)
    events=tuple(i for i,f in enumerate(base.frames,1) if f.status(zone)=="delivered")
    pulse_events=tuple(i for i in pulses if i in events)
    dose=tuple(float(np.linalg.norm(w.sent-base.cue,axis=1).sum()/np.linalg.norm(base.cue)) for w in level.arms[2:])
    winners=tuple(w.vocabulary[int(np.argmax(w.scores))] for w in arms)
    logits=max(float(np.max(np.abs(w.scores-base.scores))) for w in arms[2:])
    # Never compute amplitude contrast across a changed cell/source topology.
    loc=other=rec=le=oe=re=energy=rel=0.;pre=None;local=np.zeros(0)
    if topology:
        B,P,M=(np.stack([f.activity for f in w.frames]) for w in (base,plus,minus))
        tags=np.stack([f.final_source for f in base.frames]);odd=(P-M)*.5;even=(P+M)*.5-B
        mask=tags==zone;other_mask=(tags>=0)&~mask;rec_mask=tags==-2
        local=odd[mask]
        loc,other,rec=(float(np.linalg.norm(odd[m])) for m in (mask,other_mask,rec_mask))
        le,oe,re=(float(np.linalg.norm(even[m])) for m in (mask,other_mask,rec_mask))
        energy=loc**2/max(h.EPS**2,loc**2+other**2)
        rel=loc/max(h.EPS,float(np.linalg.norm(B[mask])))
        if events and loc>h.EPS:pre=float(np.linalg.norm(odd[:events[0]-1]))/loc
    status=("event_topology_changed" if not topology else "pulse_chemistry_refused" if not chemistry else
        "no_local_event" if not events else "local_amplitude_below_floor" if rel<MIN_LOCAL_RELATIVE_NORM else
        "nonlocal_zonal_amplitude" if energy<LOCAL_ZONAL_ENERGY else
        "pre_event_response" if pre is None or pre>MAX_PRE_EVENT_RATIO else
        "amplitude_curvature" if le>CURVATURE*loc else "graded_local_response")
    return Amplitude(status,topology,chemistry,events,pulse_events,loc,other,rec,le,oe,re,energy,rel,pre,
                     dose,loc/max(h.EPS,sum(dose)/2),logits,winners),local


@dataclass(frozen=True)
class Readout:
    margins:tuple[float,...]
    rivals:tuple[int,...]
    gain:float
    reverse_loss:float
    odd:float
    curvature:float
    status:str


def _readout(level,target,threshold):
    arms=tuple(w.arm for w in level.arms);pos=arms[0].vocabulary.index(target)
    rivals=[i for i in range(len(arms[0].vocabulary)) if i!=pos]
    ids=tuple(rivals[int(np.argmax(w.scores[rivals]))] for w in arms)
    margins=tuple(float(w.scores[pos]-w.scores[i]) for w,i in zip(arms,ids))
    gain=margins[2]-margins[0];loss=margins[0]-margins[3];odd=(gain+loss)*.5;curve=(gain-loss)*.5
    stable=len(set(ids))==1 and all(w.scores[i]-max((w.scores[j] for j in rivals if j!=i),default=-np.inf)>=h.CreditPolicy().min_rival_gap for w,i in zip(arms,ids))
    status=("rival_boundary" if not stable else "readout_curvature" if abs(curve)>CURVATURE*abs(odd) else
        "insufficient_directional_gain" if min(gain,loss,odd)<threshold.min_gain else
        "target_not_plus_winner" if arms[2].vocabulary[int(np.argmax(arms[2].scores))]!=target else "qualified_readout")
    return Readout(margins,tuple(arms[0].vocabulary[i] for i in ids),gain,loss,odd,curve,status)


@dataclass(frozen=True)
class Contrast:
    fraction:float
    early:Amplitude
    aligned:Amplitude
    early_readout:Readout
    aligned_readout:Readout
    local_phase_ratio:float|None
    phase_odd_gain:float
    status:str


@dataclass(frozen=True)
class Evaluation:
    target:int
    status:str
    contrasts:tuple[Contrast,...]
    coherence:tuple[tuple[float|None,float|None],...]
    evidence_sha:str


def assess(receiver,bank,b,plan,obs,*,target):
    """Evaluate a registered objective externally; never feed it into rollout."""
    _validate(receiver,bank,b,plan,obs)
    target=a._int(target,"predeclared target")
    if target==b.eos or target not in b.vocabulary:raise ValueError("registered non-EOS full-vocab target")
    th=plan.threshold;rows=[];vectors=[]
    for e,v in zip(*[p.levels for p in obs.phases]):
        early,_=_measure(e,PULSES[0],plan.plane.action.zone,th)
        aligned,local=_measure(v,PULSES[1],plan.plane.action.zone,th);vectors.append(local)
        er,ar=(_readout(l,target,th) for l in (e,v))
        ratio=aligned.local_per_dose/early.local_per_dose if early.local_per_dose>h.EPS else None
        gain=ar.odd-er.odd
        status=("event_topology_changed" if not early.topology_exact or not aligned.topology_exact else
            "pulse_chemistry_refused" if not early.chemistry_ok or not aligned.chemistry_ok else
            "phase_prediction_miss" if early.pulse_event_ticks or aligned.pulse_event_ticks!=PULSES[1] else
            aligned.status if aligned.status!="graded_local_response" else
            "no_amplitude_phase_advantage" if aligned.local_per_dose<MIN_PHASE_RATIO*early.local_per_dose else
            ar.status if ar.status!="qualified_readout" else
            "no_readout_phase_advantage" if gain<th.min_gain else "phase_graded_credit")
        rows.append(Contrast(e.fraction,early,aligned,er,ar,ratio,gain,status))
    coh=[]
    for i,(x,y) in enumerate(zip(vectors,vectors[1:])):
        nx,ny=float(np.linalg.norm(x)),float(np.linalg.norm(y))
        cos=nr=None
        if x.shape==y.shape and x.size and min(nx,ny)>h.EPS:
            cos=float(np.clip(np.dot(x,y)/(nx*ny),-1,1))
            sx,sy=rows[i].aligned.local_per_dose,rows[i+1].aligned.local_per_dose
            nr=max(sx/sy,sy/sx) if min(sx,sy)>h.EPS else None
        coh.append((cos,nr))
    # Last two consecutive precommitted doses must independently qualify and
    # retain the same local response direction and dose-normalized magnitude.
    # The low point may be sub-credit but may not cross topology/chemistry.
    valid_pair=all(v.status=="phase_graded_credit" for v in rows[-2:])
    pair=coh[-1];low=rows[0]
    admissible_low=(low.status in ("phase_graded_credit","local_amplitude_below_floor",
        "insufficient_directional_gain","no_readout_phase_advantage","no_amplitude_phase_advantage")
        and low.aligned_readout.gain>=-th.protected_slack and low.aligned_readout.odd>=-th.protected_slack)
    status=("phase_graded_hypothesis" if valid_pair and admissible_low
            and pair[0] is not None and pair[0]>=th.direction_cos and pair[1] is not None and pair[1]<=th.norm_ratio
            else "no_qualified_graded_hypothesis")
    digest=h._digest(plan.identity,obs.origin,target,[[[w.identity for w in l.arms] for l in p.levels] for p in obs.phases],
                     [asdict(v) for v in rows],coh,status)
    return Evaluation(target,status,tuple(rows),tuple(coh),digest)


@dataclass(frozen=True)
class Case:
    boundary:s.Boundary
    plan:Plan
    observation:Observation
    target:int


def qualify_panel(receiver,bank,discovery,fit,held,protected,fresh):
    """Independent fixed-address/schedule confirmation; no memory/weight write.

    The caller registers targets and panels before collecting; the contract
    revalidates every raw case, direction, role, clock and distinct source/form.
    It cannot prove external preregistration from supplied objects alone.
    """
    fit,held,protected=map(tuple,(fit,held,protected));rows=(discovery,)+fit+held+protected+(fresh,)
    if not all(isinstance(v,Case) for v in rows):raise ValueError("raw panel cases required")
    th=discovery.plan.threshold
    if th is None:raise ValueError("discovery lacks ladder")
    if min(map(len,(fit,held,protected)))<th.min_trials:return "insufficient_independent_panels"
    lock=Lock(discovery.plan.plane.address,discovery.plan.plane.levels);b=discovery.boundary
    if (len({v.boundary.anchor for v in rows})!=len(rows) or len({v.boundary.form for v in rows})!=len(rows)
        or len({v.plan.plane.action.source_id for v in rows if v.plan.plane is not None and v.plan.plane.action is not None})!=len(rows)
        or any(y.boundary.post.tick<=x.boundary.post.tick+HORIZON for x,y in zip(rows,rows[1:]))):
        return "reused_or_overlapping_panels"
    if any(v.plan.lock!=lock or v.boundary.vocabulary!=b.vocabulary or v.boundary.modules!=b.modules
           or s.g._role_sha(v.boundary.role)!=s.g._role_sha(b.role) or v.plan.policy!=discovery.plan.policy for v in rows[1:]):
        return "unmatched_locked_context"
    if any(v.target!=discovery.target for v in fit+held+(fresh,)):return "unmatched_objective"
    # Validate raw observations before inspecting any proposed direction.
    evals=[assess(receiver,bank,v.boundary,v.plan,v.observation,target=v.target) for v in rows]
    action=discovery.plan.plane.action
    for c in rows[1:]:
        q=c.plan.plane.action
        for x,y in ((action.native_delta,q.native_delta),(action.harmonic_delta,q.harmonic_delta)):
            nx,ny=float(np.linalg.norm(x)),float(np.linalg.norm(y))
            if min(nx,ny)<=h.EPS or np.dot(x,y)/(nx*ny)<th.direction_cos or max(nx/ny,ny/nx)>th.norm_ratio:
                return "outside_directional_coverage"
    if any(v.status!="phase_graded_hypothesis" for v in evals[:1+len(fit)+len(held)]+evals[-1:]):
        return "discovery_fit_held_or_fresh_refused"
    for ev in evals[1+len(fit)+len(held):-1]:
        for c in ev.contrasts:
            if (not c.early.topology_exact or not c.aligned.topology_exact or not c.early.chemistry_ok
                or not c.aligned.chemistry_ok or c.early.pulse_event_ticks or c.aligned.pulse_event_ticks!=PULSES[1]
                or c.aligned_readout.gain< -th.protected_slack
                or c.aligned.winners[0]!=ev.target or c.aligned.winners[2]!=ev.target):return "protected_refused"
    return "independently_confirmed_graded_credit_only"
