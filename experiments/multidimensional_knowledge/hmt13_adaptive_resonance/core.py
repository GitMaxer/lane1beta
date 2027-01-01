"""HMT13: source-resolved adaptive event rendezvous, shared exact controls.

Research-only contract over the independently reviewed HMT12 native owner.
A same-anchor unperturbed rehearsal chooses the pulse calendar WITHOUT scores.
It is not a forecast made before rehearsal, a live gate override, or learning.
Observed zonal delivery is factorized with the owner's actual connectivity;
this is an algebraic certificate, not a causal exclusion of other pathways.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from ziwago.core import event_conditioned_graded_resonance as g
r,h,t,d,s,a=g.r,g.h,g.t,g.d,g.s,g.a
H=g.HORIZON
MAX_PULSES=2
# 2 genuinely executed constant controls + 12 separately executed signed arms.
SHARED_WORK=H*(2+4*3)
CONTROL_WORK=2*H
MIN_TOTAL_LOCAL_ENERGY=.5
FACTOR_NAMES=("projection","router","atp_ado","ne_surprise","release")


@dataclass(frozen=True)
class Connectome:
    targets:np.ndarray
    weights:np.ndarray

    def __post_init__(self):
        x,y=np.asarray(self.targets),np.asarray(self.weights)
        if (x.dtype!=np.int64 or y.dtype!=np.float32 or x.shape!=y.shape or x.ndim!=3
            or min(x.shape)<1 or np.any(x<0) or np.any(x>=x.shape[1]) or not np.isfinite(y).all() or np.any(y<0)):
            raise ValueError("exact native dense zonal contact map required")
        object.__setattr__(self,"targets",a._ro(x));object.__setattr__(self,"weights",a._ro(y))

    @property
    def identity(self):return h._digest("hmt13-connectome-v1",self.targets,self.weights)

    def project(self,spikes):
        z,p,k=self.targets.shape
        v=np.asarray(spikes)
        if v.shape!=(z,1,p) or not np.isfinite(v).all():raise ValueError("spikes detached from native contacts")
        events=np.maximum(v.astype(np.float32),np.float32(0))[:,0,:,None]*self.weights
        out=np.zeros((z,p),dtype=np.float32)
        for i in range(z):np.add.at(out[i],self.targets[i].reshape(-1),events[i].reshape(-1))
        if not np.isfinite(out).all():raise ValueError("nonfinite projected native event")
        return out


@dataclass(frozen=True)
class FactorTick:
    frame_sha:str
    projected:np.ndarray  # actual native dense projection, [zone,pop]
    ne_gain:np.ndarray     # actual gain exposed by native Mesh, [zone]

    def __post_init__(self):
        h._label(self.frame_sha)
        p,n=np.asarray(self.projected),np.asarray(self.ne_gain)
        if (p.dtype!=np.float32 or n.dtype!=np.float32 or p.ndim!=2 or n.shape!=(p.shape[0],)
            or not np.isfinite(p).all() or not np.isfinite(n).all() or np.any(p<0) or np.any(n<=0)):
            raise ValueError("complete native FP32 Mesh factor receipt")
        object.__setattr__(self,"projected",a._ro(p));object.__setattr__(self,"ne_gain",a._ro(n))

    @property
    def identity(self):return h._digest(self.frame_sha,self.projected,self.ne_gain)

    def factors(self,physical):
        chem=physical.telemetry.chemistry;v=dict(chem.global_state)
        pools=chem.zone_state.astype(np.float32)
        gain=np.clip(pools[:,0],0,1)/(np.float32(1)+(np.maximum(pools[:,1],np.float32(0))/np.float32(.35))**2)
        release=np.float32(max(0.,min(2.,float(v.get("p_release",1.)))))
        route=np.maximum(physical.weights.astype(np.float32),np.float32(0))
        return self.projected,route[:,None],gain[:,None],self.ne_gain[:,None],np.full((len(route),1),release,dtype=np.float32)

    def validate(self,conn,physical,frame):
        physical.validate(frame)
        if (len(frame.final_source)!=conn.targets.shape[1] or len(frame.zone_spikes)!=conn.targets.shape[0]
            or self.projected.shape!=conn.targets.shape[:2]):
            raise ValueError("delivered source geometry mismatch")
        if self.frame_sha!=frame.identity or not np.array_equal(conn.project(physical.spikes),self.projected):
            raise ValueError("native zonal projection mismatch")
        fs=self.factors(physical)
        # Same multiplication order as the independently pinned Mesh owner.
        qualified=fs[0]*fs[1]*fs[2]*fs[3]*fs[4]
        cells=np.flatnonzero(frame.final_source>=0);z=frame.final_source[cells]
        if not cells.size:return 0.,0
        expected=np.clip(qualified[z,cells],0.,2.).astype(np.float64);actual=frame.activity[cells]
        err=float(np.max(np.abs(expected-actual)))
        if not np.allclose(expected,actual,rtol=2e-6,atol=2e-7):
            raise ValueError("delivered zonal amplitude cannot be reconstructed")
        return err,int(cells.size)


@dataclass(frozen=True)
class Arm:
    pulse:g.PulseArm
    connectome_sha:str
    factors:tuple[FactorTick,...]

    @property
    def identity(self):return h._digest(self.pulse.identity,self.connectome_sha,tuple(f.identity for f in self.factors))


@dataclass(frozen=True)
class Schedule:
    status:str
    local_events:tuple[int,...]
    early:tuple[int,...]
    aligned:tuple[int,...]
    baseline_chemistry_refusals:tuple[int,...]

    @property
    def identity(self):return h._digest(asdict(self))


def rendezvous(base,zone,threshold):
    """Use only immutable physical frames and applied chemistry, never logits.

    Find up to two ascending local deliveries with a distinct *preceding*
    nonlocal tick. Choose the most recent unused control for each rendezvous.
    The high level of the entire frozen HMT10 ladder must fit chemistry in both
    base pulse locations. The signed branches can still be refused afterwards.
    """
    fs=base.pulse.arm.frames;raw=base.pulse.physical
    if len(fs)!=H or len(raw)!=H:raise ValueError("complete rehearsal required")
    events=tuple(i for i,f in enumerate(fs,1) if f.status(zone)=="delivered")
    high=threshold.levels[-1]
    blocked=tuple(i for i,p in enumerate(raw,1) if not p.telemetry.chemistry.admits(zone,high,threshold))
    early=[];aligned=[]
    for i in events:
        if i in blocked:continue
        options=[k for k in range(1,i) if k not in events and k not in early and k not in blocked
                 and (not early or k>early[-1])]
        if not options:continue
        early.append(options[-1]);aligned.append(i)
        if len(early)==MAX_PULSES:break
    status="ready" if aligned else "no_local_delivery" if not events else "no_chemistry_admitted_matched_phase"
    return Schedule(status,events,tuple(early),tuple(aligned),blocked)


def fixed(base,zone,threshold):
    w=rendezvous(base,zone,threshold)
    return Schedule("ready",w.local_events,g.PULSES[0],g.PULSES[1],w.baseline_chemistry_refusals)


@dataclass(frozen=True)
class Signed:
    fraction:float
    plus:Arm
    minus:Arm


@dataclass(frozen=True)
class Phase:
    pulses:tuple[int,...]
    levels:tuple[Signed,...]


@dataclass(frozen=True)
class Observation:
    origin:str
    mode:str
    plan_sha:str
    connectome:Connectome
    baseline:Arm
    sham:Arm
    schedule:Schedule
    phases:tuple[Phase,...]
    physical_ticks:int

    @property
    def identity(self):
        return h._digest("hmt13-shared-observation-v1",self.origin,self.mode,self.plan_sha,self.connectome.identity,
            self.baseline.identity,self.sham.identity,self.schedule.identity,
            [(p.pulses,[(l.fraction,l.plus.identity,l.minus.identity) for l in p.levels]) for p in self.phases],self.physical_ticks)


def _level(obs,signed):return g.Level(signed.fraction,(obs.baseline.pulse,obs.sham.pulse,signed.plus.pulse,signed.minus.pulse))


def as_hmt12(obs):
    """Recompose a fixed HMT12 receipt; shared controls executed ONLY once."""
    if obs.mode!="fixed" or (obs.schedule.early,obs.schedule.aligned)!=g.PULSES:raise ValueError("fixed legacy schedule only")
    return g.Observation(obs.plan_sha,obs.origin,tuple(g.Phase(p.pulses,tuple(_level(obs,l) for l in p.levels)) for p in obs.phases))


@dataclass(frozen=True)
class Integrity:
    physical_ticks:int
    delivered_cells:int
    max_zonal_amplitude_error:float
    max_realized_relative_dose:float
    max_fp32_residual_to_tolerance:float


def validate(receiver,bank,b,plan,obs):
    expected=g.propose(receiver,bank,b,policy=plan.policy,lock=plan.lock)
    if (expected.identity!=plan.identity or plan.status!="ready" or obs.plan_sha!=plan.identity
        or obs.origin!=bank.atlas.origin or obs.mode not in ("fixed","adaptive")):
        raise ValueError("unmatched exact source plan")
    # Full online qualification includes original HMT action validation.
    for f in plan.plane.levels:t.scaled_action(receiver,plan.plane.action,f)
    return _validate_physical(b,plan,obs)


def _validate_physical(b,plan,obs):
    """Physical bytes only; also used by the forensic receipt verifier."""
    if obs.plan_sha!=plan.identity or plan.status!="ready" or obs.mode not in ("fixed","adaptive"):
        raise ValueError("unmatched physical plan")
    if obs.baseline.identity!=obs.sham.identity:raise ValueError("independent sham diverged")
    conn=obs.connectome;th=plan.threshold;zone=plan.plane.action.zone
    if conn.targets.shape[:2]!=(len(b.frame.zone_spikes),len(b.frame.final_source)):
        raise ValueError("wrong physical connectome geometry")
    base=b.initial.cue;norm=float(np.linalg.norm(base));common=obs.baseline
    count=0;cells=0;err=0.;dose_max=0.;precision=0.
    def arm(w,pulses,sign,delta):
        nonlocal count,cells,err,dose_max,precision
        p=w.pulse;ar=p.arm
        if (w.connectome_sha!=conn.identity or ar.start_sha!=common.pulse.arm.start_sha or ar.restored_sha!=b.anchor
            or ar.vocabulary!=b.vocabulary or not np.array_equal(ar.cue,base)
            or len(w.factors)!=H or len(p.physical)!=H or tuple(f.tick for f in ar.frames)!=tuple(range(b.post.tick+1,b.post.tick+H+1))):
            raise ValueError("arm owner, clock, outer cue or rollback mismatch")
        tol=max(h.EPS,1e-4*float(np.linalg.norm(delta)));dose=0.
        for i,(sent,raw,f,k) in enumerate(zip(p.sent,p.physical,ar.frames,w.factors),1):
            e,n=k.validate(conn,raw,f);err=max(err,e);cells+=n;count+=1
            if sign and i in pulses:
                residual=float(np.linalg.norm(sent-base-sign*delta))/tol;precision=max(precision,residual)
                if residual>1 or not np.any(sent!=base) or not np.array_equal(sent,p.sent[pulses[0]-1]):
                    raise ValueError("unrealized pulse dose")
            elif not np.array_equal(sent,base):raise ValueError("off-schedule physical input")
            if pulses and i<pulses[0] and (f.identity!=common.pulse.arm.frames[i-1].identity
                or raw.identity!=common.pulse.physical[i-1].identity or k.identity!=common.factors[i-1].identity):
                raise ValueError("pre-pulse state diverged")
            dose+=float(np.linalg.norm(sent-base)/norm)
        if dose>plan.policy.max_integrated_relative_norm:raise ValueError("integrated dose exceeds original cap")
        dose_max=max(dose_max,dose)
    arm(obs.baseline,(),0,np.zeros(h.DIM));arm(obs.sham,(),0,np.zeros(h.DIM))
    wanted=(rendezvous if obs.mode=="adaptive" else fixed)(obs.baseline,zone,th)
    if wanted!=obs.schedule:raise ValueError("calendar not derived from score-blind rehearsal")
    if wanted.status!="ready":
        if obs.phases or count!=CONTROL_WORK or obs.physical_ticks!=count:raise ValueError("refused calendar executed signed arms")
        return Integrity(count,cells,err,dose_max,precision)
    if tuple(p.pulses for p in obs.phases)!=(wanted.early,wanted.aligned):raise ValueError("incomplete matched calendar")
    for p in obs.phases:
        if tuple(l.fraction for l in p.levels)!=plan.plane.levels:raise ValueError("partial frozen amplitude ladder")
        for l in p.levels:
            delta=plan.plane.action.native_delta*l.fraction
            arm(l.plus,p.pulses,1,delta);arm(l.minus,p.pulses,-1,delta)
    for e,v in zip(*[p.levels for p in obs.phases]):
        for x,y in ((e.plus,v.plus),(e.minus,v.minus)):
            if not np.array_equal(x.pulse.sent[np.array(wanted.early)-1],y.pulse.sent[np.array(wanted.aligned)-1]):
                raise ValueError("equal-dose intervention mismatch")
    if count!=SHARED_WORK or obs.physical_ticks!=count:raise ValueError("untrue physical work count")
    return Integrity(count,cells,err,dose_max,precision)


@dataclass(frozen=True)
class FactorCredit:
    cells:int
    observed_log_odd_norm:float
    residual_norm:float
    relative_residual:float|None
    directional_share:tuple[float,...]|None  # signed projection onto measured log odd
    status:str


def factor_credit(obs,l,zone,topology):
    if not topology:return FactorCredit(0,0.,0.,None,None,"event_topology_changed")
    # Only actual unsaturated, positive, source-matched local deliveries in all
    # arms. Recurrence, clip and zero factors are not attributed to the zone.
    b,p,m=obs.baseline,l.plus,l.minus;values=[];pieces=[]
    for i,(bf,pf,mf) in enumerate(zip(b.pulse.arm.frames,p.pulse.arm.frames,m.pulse.arm.frames)):
        mask=(bf.final_source==zone)&(bf.activity>0)&(bf.activity<2)&(pf.activity>0)&(pf.activity<2)&(mf.activity>0)&(mf.activity<2)
        indices=np.flatnonzero(mask)
        if indices.size==0:continue
        def f(w):
            arrays=w.factors[i].factors(w.pulse.physical[i]);return np.stack([np.broadcast_to(z,w.factors[i].projected.shape)[zone,indices] for z in arrays]).astype(np.float64)
        B,P,M=(f(w) for w in (b,p,m));good=np.all((B>0)&(P>0)&(M>0),axis=0)
        inds=indices[good]
        if inds.size:
            values.extend((np.log(pf.activity[inds])-np.log(mf.activity[inds]))*.5)
            pieces.append((np.log(P[:,good])-np.log(M[:,good]))*.5)
    if not values:return FactorCredit(0,0.,0.,None,None,"no_unsaturated_local_factor_support")
    observed=np.array(values);mat=np.concatenate(pieces,axis=1);res=float(np.linalg.norm(mat.sum(axis=0)-observed));norm=float(np.linalg.norm(observed))
    if norm<=1e-7:return FactorCredit(len(values),norm,res,None,None,"below_factor_resolution")
    relative=res/norm;shares=tuple(float(row@observed/(norm*norm)) for row in mat)
    status="factor_reconstructed" if res<=max(1e-6*np.sqrt(len(values)),.05*norm) else "factor_residual_refused"
    return FactorCredit(len(values),norm,res,relative,shares,status)


@dataclass(frozen=True)
class Contrast:
    fraction:float
    early:g.Amplitude
    aligned:g.Amplitude
    early_total_local_energy:float
    aligned_total_local_energy:float
    early_factor:FactorCredit
    aligned_factor:FactorCredit
    early_readout:g.Readout
    aligned_readout:g.Readout
    phase_ratio:float|None
    status:str


@dataclass(frozen=True)
class Evaluation:
    status:str
    integrity:Integrity
    contrasts:tuple[Contrast,...]
    coherence:tuple[tuple[float|None,float|None],...]
    evidence_sha:str


def _total_local(m):
    L,N,R=m.local_odd_norm,m.other_zonal_odd_norm,m.recurrent_odd_norm
    return L*L/max(h.EPS*h.EPS,L*L+N*N+R*R)


def assess(receiver,bank,b,plan,obs,*,target):
    integrity=validate(receiver,bank,b,plan,obs)
    target=a._int(target,"precommitted objective")
    if target==b.eos or target not in b.vocabulary:raise ValueError("registered non-EOS label required")
    return _evaluate(plan,obs,target,integrity)


def _evaluate(plan,obs,target,integrity):
    """Metric recomputation after physical validation, not action admission."""
    if obs.schedule.status!="ready":return Evaluation(obs.schedule.status,integrity,(),(),h._digest(obs.identity,target,asdict(integrity)))
    rows=[];vec=[];zone=plan.plane.action.zone;th=plan.threshold
    for e,v in zip(*[p.levels for p in obs.phases]):
        le,lv=_level(obs,e),_level(obs,v)
        early,_=g._measure(le,obs.schedule.early,zone,th);aligned,local=g._measure(lv,obs.schedule.aligned,zone,th);vec.append(local)
        ef,af=factor_credit(obs,e,zone,early.topology_exact),factor_credit(obs,v,zone,aligned.topology_exact)
        er,ar=g._readout(le,target,th),g._readout(lv,target,th)
        a_tot=_total_local(aligned);e_tot=_total_local(early)
        ratio=aligned.local_per_dose/early.local_per_dose if early.local_per_dose>h.EPS else None
        status=("event_topology_changed" if not early.topology_exact or not aligned.topology_exact else
            "pulse_chemistry_refused" if not early.chemistry_ok or not aligned.chemistry_ok else
            "phase_prediction_miss" if early.pulse_event_ticks or aligned.pulse_event_ticks!=obs.schedule.aligned else
            aligned.status if aligned.status!="graded_local_response" else
            "recurrent_or_nonlocal_energy" if a_tot<MIN_TOTAL_LOCAL_ENERGY else
            af.status if af.status!="factor_reconstructed" else
            "no_amplitude_phase_advantage" if aligned.local_per_dose<g.MIN_PHASE_RATIO*early.local_per_dose else
            ar.status if ar.status!="qualified_readout" else
            "no_readout_phase_advantage" if ar.odd-er.odd<th.min_gain else "phase_graded_credit")
        rows.append(Contrast(e.fraction,early,aligned,e_tot,a_tot,ef,af,er,ar,ratio,status))
    coherence=[]
    for i,(x,y) in enumerate(zip(vec,vec[1:])):
        nx,ny=float(np.linalg.norm(x)),float(np.linalg.norm(y));cos=nr=None
        if x.shape==y.shape and x.size and min(nx,ny)>h.EPS:
            cos=float(np.clip(x@y/(nx*ny),-1,1));sx,sy=rows[i].aligned.local_per_dose,rows[i+1].aligned.local_per_dose
            nr=max(sx/sy,sy/sx) if min(sx,sy)>h.EPS else None
        coherence.append((cos,nr))
    low=rows[0];pair=coherence[-1]
    acceptable=(low.status in ("phase_graded_credit","local_amplitude_below_floor","insufficient_directional_gain",
        "no_readout_phase_advantage","no_amplitude_phase_advantage") and low.aligned_readout.gain>=-th.protected_slack
        and low.aligned_readout.odd>=-th.protected_slack)
    good=(all(c.status=="phase_graded_credit" for c in rows[-2:]) and acceptable and pair[0] is not None
          and pair[0]>=th.direction_cos and pair[1] is not None and pair[1]<=th.norm_ratio)
    status="adaptive_phase_hypothesis_only" if good else "no_qualified_graded_hypothesis"
    return Evaluation(status,integrity,tuple(rows),tuple(coherence),h._digest(obs.identity,target,asdict(integrity),[asdict(c) for c in rows],coherence,status))
