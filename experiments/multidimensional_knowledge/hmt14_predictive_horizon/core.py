"""HMT14: pre-event, source-disjoint calibrated physical clock.

Forecasts condition on already observed source state, not target scores or
future rollout. Fit/calibration/test owners AND ordered forms are disjoint.
Only a hypothesis can be admitted; this module never updates native weights.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import itertools
import math
import numpy as np
from experiments.multidimensional_knowledge.hmt13_adaptive_resonance import core as m
g,h,t,a,s=m.g,m.h,m.t,m.a,m.s
H=m.H
D=20
# 0 = chemically admissible non-delivery; 1 = admissible delivery; 2 = blocked.
N,E,B=0,1,2
THRESHOLDS=(.45,.55,.65,.75)
MIN_CALENDAR_COUNT=4
MIN_OWNER_COUNT=2
MIN_ACCURACY=.75
MIN_SUPPORT=2.0
SHADOW_THRESHOLD=.25
RESERVE_LIMIT=.02


@dataclass(frozen=True)
class Snapshot:
    owner:str
    weight_sha:str
    source_sha:str
    tick:int
    form:tuple[int,int]
    plan_sha:str
    features:np.ndarray
    def __post_init__(self):
        for v in (self.owner,self.weight_sha,self.source_sha,self.plan_sha):h._label(v)
        if len(self.form)!=2 or any(type(i) is not int or i<0 for i in self.form) or type(self.tick) is not int or self.tick<0:
            raise ValueError("invalid ordered source identity")
        x=h._array(self.features,(D,))
        if np.any(np.abs(x)>1+1e-10):raise ValueError("bounded physical feature vector")
        object.__setattr__(self,"features",x)
    @property
    def identity(self):return h._digest("hmt14-source-v1",self.owner,self.weight_sha,self.source_sha,self.tick,self.form,self.plan_sha,self.features)


def snapshot(receiver,bank,b,plan,weight_sha):
    """20 bounded features; NO token IDs as coordinates, future frames or logits."""
    if g.propose(receiver,bank,b,policy=plan.policy,lock=plan.lock).identity!=plan.identity or plan.status!="ready":
        raise ValueError("exact native source plan required")
    q=plan.plane.action;z=q.zone;module=q.module;plane=q.plane;f=b.frame
    post,pre=b.post,b.pre
    i=module
    if post.zone_ids[i]!=z or f.tick!=post.tick:raise ValueError("source geometry not matched")
    # Unit-plane relationship in the actual chart (not flattened 64D cosine).
    basis=a._basis(receiver.geometry.frequencies[module])
    old=basis[b.previous.bins[module]].sum(axis=0)[plane]
    new=basis[b.initial.bins[module]].sum(axis=0)[plane]
    o,n=float(np.linalg.norm(old)),float(np.linalg.norm(new))
    cos=float(old@new/max(h.EPS,o*n));sin=float((old[0]*new[1]-old[1]*new[0])/max(h.EPS,o*n))
    state,receipt=s.boundary_state(receiver,b)
    vec=state.coordinates[module].reshape(h.P,2)[plane]
    local=f.final_source==z;rec=f.final_source==-2
    energy=float(np.linalg.norm(f.activity));magnitude=float(np.linalg.norm(vec))
    sat=lambda x:float(x/(1+abs(x)))
    x=np.array([local.mean(),float(np.linalg.norm(f.activity[local])/max(h.EPS,energy)),
        float(np.linalg.norm(f.activity[rec])/max(h.EPS,energy)),min(1.,f.zone_spikes[z]/len(local)),
        float(z in f.active_zones),post.atp[i],post.ado[i],post.atp[i]-pre.atp[i],post.ado[i]-pre.ado[i],
        sat(post.ach),sat(post.ne),sat(post.da),sat(post.ht),sat(post.f_mod),
        plan.plane.levels[-1],float(np.linalg.norm(q.native_delta)/np.linalg.norm(b.initial.cue)),
        cos,sin,sat(magnitude),sat(float(receipt.alignment[module] or 0.))],dtype=np.float64)
    return Snapshot(receiver.owner,h._label(weight_sha),b.identity,post.tick,(b.previous.token,b.initial.token),plan.identity,x)


@dataclass(frozen=True)
class Example:
    source:Snapshot
    labels:tuple[int,...]
    witness_sha:str
    def __post_init__(self):
        if len(self.labels)!=H or any(type(x) is not int or x not in (N,E,B) for x in self.labels):
            raise ValueError("eight exact physical observations required")
        h._label(self.witness_sha)
    @property
    def identity(self):return h._digest(self.source.identity,self.labels,self.witness_sha)


def labels_from_arm(plan,arm):
    return tuple(B if not p.telemetry.chemistry.admits(plan.plane.action.zone,plan.plane.levels[-1],plan.threshold)
        else E if f.status(plan.plane.action.zone)=="delivered" else N
        for p,f in zip(arm.pulse.physical,arm.pulse.arm.frames))


def _distinct(rows):
    if not rows or len(set(r.source.source_sha for r in rows))!=len(rows):raise ValueError("duplicate or empty source evidence")
    if len({(r.source.owner,r.source.form) for r in rows})!=len(rows) or len({(r.source.owner,r.source.tick) for r in rows})!=len(rows):
        raise ValueError("duplicate owner form or physical clock")
    by_owner={}
    for r in rows:
        key=r.source.owner;sha=r.source.weight_sha
        if key in by_owner and by_owner[key]!=sha:raise ValueError("owner weights changed")
        by_owner[key]=sha
    if len(set(by_owner.values()))!=len(by_owner):raise ValueError("nominally independent owners share weights")
    return by_owner


def _disjoint(left,right):
    for field in ("owner","weight_sha","form","source_sha"):
        if {getattr(r.source,field) for r in left}&{getattr(r.source,field) for r in right}:
            raise ValueError("split overlap: "+field)


@dataclass(frozen=True)
class Model:
    examples:tuple[Example,...]
    prior:np.ndarray
    scale:np.ndarray
    def __post_init__(self):
        _distinct(self.examples)
        p=h._array(self.prior,(H,3));sc=h._array(self.scale,(D,))
        if np.any(p<=0) or not np.allclose(p.sum(axis=1),1) or np.any(sc<=0):raise ValueError("invalid normalized predictor")
        object.__setattr__(self,"prior",p);object.__setattr__(self,"scale",sc)
    @property
    def identity(self):return h._digest("hmt14-kernel-clock-v1",[x.identity for x in self.examples],self.prior,self.scale)


def fit(rows):
    rows=tuple(rows);owners=_distinct(rows)
    if len(owners)<2:raise ValueError("two genuinely distinct fit owners required")
    x=np.stack([r.source.features for r in rows]);y=np.eye(3)[np.array([r.labels for r in rows])]
    # Fixed shrinkage per physical feature, no optimization on held data.
    return Model(rows,(y.sum(axis=0)+1)/(len(rows)+3),np.maximum(np.std(x,axis=0),.15))


def probabilities(model,source,*,prior_only=False):
    x=np.stack([r.source.features for r in model.examples]);y=np.eye(3)[np.array([r.labels for r in model.examples])]
    d=np.mean(((x-source.features)/model.scale)**2,axis=1)
    # Continuous local atlas, nonparametric and low-rank; no learned token IDs.
    k=np.exp(-2*d);support=float(k.sum())
    # Broader marginal prior guards undercovered geometry.
    p=(np.einsum("i,ihc->hc",k,y)+2*model.prior)/(support+2)
    return (model.prior.copy() if prior_only else p),support


@dataclass(frozen=True)
class Calendar:
    early:tuple[int,...]
    aligned:tuple[int,...]
    confidence:float
    def __post_init__(self):
        if (len(self.early)!=len(self.aligned) or len(self.early)>2
            or tuple(sorted(set(self.early)))!=self.early or tuple(sorted(set(self.aligned)))!=self.aligned
            or set(self.early)&set(self.aligned) or any(not 1<=e<v<=H for e,v in zip(self.early,self.aligned))
            or not math.isfinite(self.confidence) or not 0<=self.confidence<=1):
            raise ValueError("bounded distinct preceding controls")
        if not self.early and self.confidence!=0:raise ValueError("abstention must be explicit")


def choose(p,threshold):
    # Maximize number of qualified matched events, then worst-case marginal
    # confidence, then sum, then earliest/nearest deterministic tie-break.
    # This is NOT probability of the entire correlated calendar.
    options=[(e+1,v+1,min(float(p[e,N]),float(p[v,E]))) for e in range(H) for v in range(e+1,H)
             if min(p[e,N],p[v,E])>=threshold]
    best=Calendar((),(),0.);key=(0,0.,0.,0,0)
    for count in (1,2):
        for pairs in itertools.combinations(options,count):
            early=tuple(x[0] for x in pairs);aligned=tuple(x[1] for x in pairs)
            if tuple(sorted(set(early)))!=early or tuple(sorted(set(aligned)))!=aligned or set(early)&set(aligned):continue
            val=(count,min(x[2] for x in pairs),sum(x[2] for x in pairs),-sum(v-e for e,v in zip(early,aligned)),-sum(aligned))
            if val>key:best=Calendar(early,aligned,val[1]);key=val
    return best


def matched(calendar,labels):
    return bool(calendar.aligned) and all(labels[i-1]==N for i in calendar.early) and all(labels[i-1]==E for i in calendar.aligned)


@dataclass(frozen=True)
class Calibration:
    model_sha:str
    examples:tuple[Example,...]
    rows:tuple[tuple[float,int,int,int],...] # threshold, issued, matched, distinct owners
    threshold:float|None
    status:str
    @property
    def identity(self):return h._digest("hmt14-calibration-v1",self.model_sha,[e.identity for e in self.examples],self.rows,self.threshold,self.status)


def calibrate(model,rows):
    if model.identity!=fit(model.examples).identity:raise ValueError("unmatched exact fit model")
    rows=tuple(rows);_distinct(rows);_disjoint(model.examples,rows)
    stats=[]
    for threshold in THRESHOLDS:
        issued=[]
        for r in rows:
            p,sp=probabilities(model,r.source);c=choose(p,threshold)
            if sp>=MIN_SUPPORT and c.aligned:issued.append((r,matched(c,r.labels)))
        count=len(issued);hits=sum(v for _,v in issued);owners=len({r.source.owner for r,_ in issued})
        stats.append((threshold,count,hits,owners))
    ok=[v for v in stats if v[1]>=MIN_CALENDAR_COUNT and v[3]>=MIN_OWNER_COUNT and v[2]/v[1]>=MIN_ACCURACY]
    # Empirical calibration, NOT a distribution-free guarantee.
    selected=max(ok,key=lambda v:(v[1],v[2]/v[1],v[0]))[0] if ok else None
    return Calibration(model.identity,rows,tuple(stats),selected,"empirical_calibrated" if ok else "calibration_refused")


@dataclass(frozen=True)
class Forecast:
    snapshot_sha:str
    model_sha:str
    calibration_sha:str
    threshold:float
    probabilities:np.ndarray
    support:float
    calendar:Calendar
    admitted:bool
    status:str
    @property
    def identity(self):return h._digest("hmt14-precommitted-forecast-v1",self.snapshot_sha,self.model_sha,self.calibration_sha,
        self.threshold,self.probabilities,self.support,asdict(self.calendar),self.admitted,self.status)


def forecast(model,cal,source):
    if cal.model_sha!=model.identity or cal.identity!=calibrate(model,cal.examples).identity:
        raise ValueError("unmatched exact calibration")
    # Check group and form isolation for each held source, not merely a label.
    for r in (*model.examples,*cal.examples):
        if any(getattr(r.source,k)==getattr(source,k) for k in ("owner","weight_sha","form","source_sha")):
            raise ValueError("held source overlap")
    p,sp=probabilities(model,source)
    threshold=cal.threshold if cal.threshold is not None else SHADOW_THRESHOLD
    c=choose(p,threshold);supported=sp>=MIN_SUPPORT
    admitted=bool(cal.threshold is not None and supported and c.aligned)
    status=("admitted_forecast" if admitted else "calibration_refused" if cal.threshold is None else
            "out_of_support" if not supported else "no_confident_calendar")
    return Forecast(source.identity,model.identity,cal.identity,threshold,a._ro(p),sp,c,admitted,status)


def brier(p,labels):
    return float(np.mean(np.sum((p-np.eye(3)[np.asarray(labels)])**2,axis=1)))


@dataclass(frozen=True)
class Credit:
    status:str
    max_reserve_loss:float
    minimum_availability:float
    protected_margin_gain:float|None
    physical_status:str
    evidence_sha:str


def reserve_credit(obs,ev,plan,source,ticket,*,target):
    """Require actual signed response, worst-case resource reserve, and
    stable source-disjoint evidence. No parameter/engram write."""
    if (source.plan_sha!=plan.identity or obs.plan_sha!=plan.identity or ticket.snapshot_sha!=source.identity
        or (obs.schedule.early,obs.schedule.aligned)!=(ticket.calendar.early,ticket.calendar.aligned)):
        raise ValueError("credit detached from frozen source/calendar")
    max_loss=0.;minimum=1.;gain=None
    for phase in obs.phases:
        for l in phase.levels:
            for w in (l.plus,l.minus):
                for bp,rp in zip(obs.baseline.pulse.physical,w.pulse.physical):
                    b=bp.telemetry.chemistry.zone_state;v=rp.telemetry.chemistry.zone_state
                    ba=b[:,0]*(1-b[:,1]);va=v[:,0]*(1-v[:,1])
                    max_loss=max(max_loss,float(np.max(ba-va)));minimum=min(minimum,float(va[plan.plane.action.zone]))
    if ev.contrasts:gain=min(x.aligned_readout.gain for x in ev.contrasts[-2:])
    status=("not_calibrated" if not ticket.admitted else "metabolic_reserve_refused" if max_loss>RESERVE_LIMIT else
        "chemistry_floor_refused" if minimum<plan.threshold.min_availability else
        ev.status if ev.status!="adaptive_phase_hypothesis_only" else "source_disjoint_hypothesis_only")
    return Credit(status,max_loss,minimum,gain,ev.status,h._digest(ticket.identity,obs.identity,ev.evidence_sha,target,status,max_loss,minimum,gain))
