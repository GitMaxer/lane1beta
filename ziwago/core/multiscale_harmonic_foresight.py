"""HMT-8: evidence-qualified multiscale counterfactual navigation.

Two interventions maximum, then four untouched physical decisions. The
1/2/4 continuation horizons are measured from one uninterrupted history,
never extrapolated from logits. HMT7 supplies the fresh causal impulse.
Certificates only summarize independent measured panels; selection has
no target, decoder weight update, or speculative activation of Flat.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import math
import numpy as np
from . import adaptive_harmonic_planning as g

a,h,x,c,t=g.a,g.h,g.x,g.c,g.t
HORIZONS=(1,2,4)
WINDOWS=6
WORK_PER_RANK=len(g.ARMS)*WINDOWS
SCHEMA="hmt8-multiscale-foresight-v1"


@dataclass(frozen=True)
class Schedule:
    tokens: tuple[int,...]
    cues: tuple[np.ndarray,...]

    def __post_init__(self):
        tokens=tuple(a._int(v,"continuation token") for v in self.tokens)
        cues=tuple(h._array(v,(h.DIM,)) for v in self.cues)
        if len(tokens)!=4 or len(cues)!=4 or any(np.linalg.norm(v)<=h.EPS for v in cues):
            raise ValueError("four nonzero explicit continuation cues required")
        object.__setattr__(self,"tokens",tokens)
        object.__setattr__(self,"cues",cues)

    @property
    def identity(self):
        return h._digest(self.tokens,*self.cues)


def validate_schedule(start,schedule):
    if (not isinstance(schedule,Schedule) or any(v not in start.plan.vocabulary for v in schedule.tokens)
        or not np.array_equal(schedule.cues[0],start.plan.continuation)):
        raise ValueError("continuation schedule must bind HMT7 and full vocabulary")


@dataclass(frozen=True)
class Policy:
    planning: g.Policy=g.Policy()
    max_ranks: int=2
    max_work_ticks: int=72
    dose_penalty: float=.01
    delay_penalty: float=.001

    def __post_init__(self):
        if not isinstance(self.planning,g.Policy): raise ValueError("HMT7 planning policy required")
        for key,cap in (("max_ranks",self.planning.max_inputs),("max_work_ticks",WORK_PER_RANK*16)):
            v=a._int(getattr(self,key),key,1)
            if v>cap: raise ValueError("foresight budget: "+key)
            object.__setattr__(self,key,v)
        for key in ("dose_penalty","delay_penalty"):
            object.__setattr__(self,key,a._real(getattr(self,key),key,0.,1.))


def work_plan(policy,ranks):
    ranks=tuple(a._int(i,"exploration rank") for i in ranks)
    if (not ranks or ranks!=tuple(sorted(set(ranks))) or max(ranks)>=policy.planning.max_inputs
        or len(ranks)>policy.max_ranks or len(ranks)*WORK_PER_RANK>policy.max_work_ticks):
        raise ValueError("multiscale counterfactual work budget")
    return ranks


@dataclass(frozen=True)
class Observation:
    schedule_sha: str
    exploratory: g.Observation  # six extended traces, same HMT7 decisions at the prefix
    final_chemistry: tuple[a.ResonanceChemistry,...]

    @property
    def identity(self):
        return h._digest(self.schedule_sha,self.exploratory.identity,[asdict(z) for z in self.final_chemistry])


@dataclass(frozen=True)
class Evidence:
    status: str
    candidate: g.Candidate | None=None
    advantages: tuple[tuple[float,...],...] = () # [horizon, frozen/first_only/feedback_only]
    retention: tuple[float,...]=()             # all six actual windows vs base
    margins: tuple[tuple[float,...],...]=()    # [arm, physical tick]
    cost: float=0.


def _prefix(obs):
    return replace(obs,traces=tuple(replace(z,windows=z.windows[:3],chemistry=z.chemistry[:3])
                                    for z in obs.traces))


def assess(receiver,atlas,graph,start,schedule,observation,*,targets,policy=Policy()):
    """Labels are consumed only after all counterfactual decisions are recorded."""
    if graph.policy!=policy.planning: raise ValueError("planning policy mismatch")
    validate_schedule(start,schedule)
    if not isinstance(observation,Observation) or observation.schedule_sha!=schedule.identity:
        raise ValueError("unbound continuation receipt")
    obs=observation.exploratory;p=policy.planning
    work_plan(policy,(obs.exploration_rank,))
    if obs.explore is not True: raise ValueError("explicit exploratory evidence required")
    tr=obs.traces
    if (len(tr)!=len(g.ARMS) or len(observation.final_chemistry)!=len(g.ARMS)
        or any(len(z.windows)!=WINDOWS or len(z.chemistry)!=WINDOWS for z in tr)):
        return Evidence("incomplete_multiscale_controls")
    targets=tuple(a._int(v,"post observation target") for v in targets)
    vocab=start.plan.vocabulary
    if len(targets)!=WINDOWS or any(v not in vocab for v in targets):
        raise ValueError("six registered post-observation targets required")
    prefix=g.assess(receiver,atlas,graph,start,_prefix(obs),targets=targets[:3])
    if prefix.status not in ("adaptive_trajectory_positive","no_adaptive_advantage","retention_harm"):
        return Evidence(prefix.status)
    q=prefix.candidate
    if q is None: return Evidence("missing_candidate")
    other=g.discover_after(receiver,atlas,start,tr[5].windows[0],tr[5].chemistry[1],
                           applied=False,policy=p)
    control=g.select(receiver,atlas,graph,start,other,explore=True,exploration_rank=obs.exploration_rank)
    zones={start.first_action.zone,start.frozen_action.zone,q.action.zone}
    if control.candidate is not None: zones.add(control.candidate.action.zone)
    tick=start.initial.tick
    m=[]
    for row,post in zip(tr,observation.final_chemistry):
        prev=None;vals=[]
        for k,(w,ch) in enumerate(zip(row.windows,row.chemistry)):
            t._chemistry(receiver,ch,tick+k)
            if (len(w.frames)!=1 or w.frames[0].tick!=tick+k+1 or w.vocabulary!=vocab
                or w.restored_sha!=start.initial.anchor_sha or
                (prev is not None and (w.start_sha!=prev.end_sha or ch.time_ms<=row.chemistry[k-1].time_ms))
                or not ch.awake):
                return Evidence("unmatched_multiscale_chain")
            if k>=2 and not np.array_equal(w.cue,schedule.cues[k-2]):
                return Evidence("intervention_in_untouched_tail")
            if not np.any(w.frames[0].final_source>=0):
                return Evidence("eventless_window")
            if not g._local_boundary(w.frames[0],tr[0].windows[k].frames[0],zones):
                return Evidence("nonlocal_event_boundary")
            ix=vocab.index(targets[k]);vals.append(float(w.scores[ix]-max(np.delete(w.scores,ix))))
            prev=w
        t._chemistry(receiver,post,tick+WINDOWS)
        if post.time_ms<=row.chemistry[-1].time_ms or not post.awake:
            return Evidence("invalid_terminal_chemistry")
        m.append(vals)
    # Identical interventions must produce identical full prefixes, not just
    # their score; base and sham must therefore agree until the final state.
    for i,row in enumerate(tr):
        for j,other in enumerate(tr[:i]):
            for k,(w,v) in enumerate(zip(row.windows,other.windows)):
                if w.start_sha!=v.start_sha or row.chemistry[k]!=other.chemistry[k]:
                    return Evidence("multiscale_prefix_mismatch")
                if not np.array_equal(w.cue,v.cue): break
                if w.identity!=v.identity: return Evidence("multiscale_prefix_mismatch")
            else:
                if observation.final_chemistry[i]!=observation.final_chemistry[j]:
                    return Evidence("multiscale_prefix_mismatch")
    m=np.asarray(m);ret=m[4]-m[0]
    adv=np.asarray([[m[4,k+1]-m[j,k+1] for j in (3,2,5)] for k in HORIZONS])
    cost=float(np.linalg.norm(start.first_action.native_delta)/np.linalg.norm(start.initial.cue))+q.cost
    if not np.isfinite(m).all(): return Evidence("nonfinite_margin")
    ret_tuple=tuple(map(float,ret));adv_tuple=tuple(tuple(map(float,v)) for v in adv)
    def out(status):return Evidence(status,q,adv_tuple,ret_tuple,tuple(tuple(map(float,v)) for v in m),cost)
    if np.any(ret<-p.protection_slack): return out("multiscale_retention_harm")
    # Terminal support is mandatory: a transient early lead is not foresight.
    if min(adv[-1])<p.min_gain: return out("terminal_advantage_missing")
    return out("multiscale_positive")


@dataclass(frozen=True)
class Case:
    start: g.Start
    schedule: Schedule
    observation: Observation
    targets: tuple[int,...]


@dataclass(frozen=True)
class Certificate:
    reference: g.Route  # HMT7 context/geometry reference, not an installed HMT7 route
    schedule_sha: str
    lower: tuple[tuple[float,...],...]
    upper: tuple[tuple[float,...],...]
    tick: int
    evidence_sha: str

    @property
    def key(self): return self.reference.key+(self.schedule_sha,)

    @property
    def identity(self):
        return h._digest(self.reference.identity,self.schedule_sha,self.lower,self.upper,self.tick,self.evidence_sha)


@dataclass(frozen=True)
class Atlas:
    receiver_id: str
    atlas_sha: str
    origin: str
    tick: int
    policy: Policy
    certificates: tuple[Certificate,...]=()

    @property
    def identity(self):
        return h._digest(SCHEMA,self.receiver_id,self.atlas_sha,self.origin,self.tick,
                         asdict(self.policy),[v.identity for v in self.certificates])


def initial_atlas(receiver,atlas,*,policy=Policy()):
    x._validate_atlas(receiver,atlas)
    return Atlas(receiver.identity,atlas.identity,atlas.origin,atlas.tick,policy)


def validate_atlas(receiver,atlas,book):
    x._validate_atlas(receiver,atlas)
    if (not isinstance(book,Atlas) or book.receiver_id!=receiver.identity or book.atlas_sha!=atlas.identity
        or book.origin!=atlas.origin or book.tick<atlas.tick or not isinstance(book.policy,Policy)):
        raise ValueError("exact HMT5 owner, origin and revision required")
    p=book.policy.planning;keys=[q.key for q in book.certificates]
    if len(keys)>p.max_routes or keys!=sorted(set(keys)):
        raise ValueError("multiscale memory capacity or duplicate key")
    available=g._available(atlas)
    for cert in book.certificates:
        r=cert.reference;lo=np.asarray(cert.lower);hi=np.asarray(cert.upper)
        if (not isinstance(r,g.Route) or len(r.key)!=7 or any(k not in available for k in r.key[:3]) or
            r.key[0]==r.key[1] or r.key[0]==r.key[2] or r.key[3] not in r.vocabulary or
            r.tick!=0 or r.lower!=(0.,)*3 or r.upper!=(0.,)*3 or r.mean!=(0.,)*3 or r.evidence_sha!="fit" or
            np.linalg.norm(r.continuation)<=h.EPS or
            not atlas.tick<r.initial.tick<r.fresh.tick<cert.tick<=book.tick or
            r.fresh.tick!=r.initial.tick+1 or not 0<r.radius<=p.max_radius or
            lo.shape!=(3,3) or hi.shape!=(3,3) or not np.isfinite(lo).all() or not np.isfinite(hi).all()
            or np.any(hi<lo) or np.any(hi-lo>p.max_fit_width) or min(lo[-1])-p.prediction_slack<p.min_gain
            or r.initial.origin!=book.origin or r.fresh.origin!=book.origin):
            raise ValueError("malformed multiscale certificate")
        for ctx,k in ((r.initial,r.key[0]),(r.fresh,r.key[2])):
            x._validate_context(receiver,ctx)
            e=available[k]
            if x._distance(receiver,ctx,e.prototype,atlas.policy)>e.radius:
                raise ValueError("certificate outside atlas coverage")
        g._modules(r.key[6])
        for lab in (*r.key[:3],r.key[4],r.key[5],cert.schedule_sha,cert.evidence_sha):h._label(lab)
        for k,pair in zip(r.key[:3],(*r.seed_pairs,r.fresh_pair)):
            e=available[k].prototype
            if min(np.linalg.norm(pair),np.linalg.norm(receiver.maps[e.module,e.plane]@pair))<=h.EPS:
                raise ValueError("zero reference impulse")
    if book.certificates and book.tick!=max(q.tick for q in book.certificates):
        raise ValueError("multiscale memory chronology")


@dataclass(frozen=True)
class Qualification:
    status: str
    before_sha: str
    after_sha: str
    certificate_id: str | None=None
    case_statuses: tuple[str,...]=()


def qualify(receiver,atlas,graph,book,fit,held,protected,fresh,*,commit_chemistry):
    """Fit-only bounds and geometry; held/fresh only accept or reject."""
    validate_atlas(receiver,atlas,book);g.validate_graph(receiver,atlas,graph)
    p=book.policy.planning
    if graph.policy!=p: raise ValueError("planning policy mismatch")
    statuses=()
    def refuse(s):return book,Qualification(s,book.identity,book.identity,case_statuses=statuses)
    fit,held,protected=map(tuple,(fit,held,protected));rows=fit+held+protected+(fresh,)
    if min(map(len,(fit,held,protected)))<p.min_trials or max(map(len,(fit,held,protected)))>p.max_trials_per_panel:
        return refuse("panel_budget")
    if any(not isinstance(z,Case) or z.observation.exploratory.explore is not True for z in rows):
        return refuse("explicit_exploration_cases_required")
    if len({z.observation.exploratory.exploration_rank for z in rows})!=1:
        return refuse("exploration_protocol_conflict")
    ticks=[z.start.initial.tick for z in rows]
    if (ticks!=sorted(set(ticks)) or ticks[0]<=max(book.tick,graph.tick) or
        any(i+WINDOWS>=j for i,j in zip(ticks,ticks[1:])) or
        len({z.start.initial.anchor_sha for z in rows})!=len(rows) or
        len({z.start.initial.source_id for z in rows})!=len(rows)):
        return refuse("nonindependent_or_overlapping")
    es=[assess(receiver,atlas,graph,z.start,z.schedule,z.observation,targets=z.targets,policy=book.policy) for z in rows]
    statuses=tuple(e.status for e in es);nf,nh=len(fit),len(held)
    if any(e.status!="multiscale_positive" for e in es[:nf+nh]+[es[-1]]):
        return refuse("nonpositive_learning_panel")
    if any(e.status not in ("multiscale_positive","terminal_advantage_missing") or not e.retention for e in es[nf+nh:-1]):
        return refuse("protected_retention_or_coverage")
    key=g._key(rows[0].start,es[0].candidate);schedule=rows[0].schedule.identity
    if any(e.candidate is None or g._key(z.start,e.candidate)!=key or z.schedule.identity!=schedule
           for z,e in zip(rows,es)): return refuse("transition_or_schedule_conflict")
    if any(q.key==key+(schedule,) for q in book.certificates): return refuse("already_qualified")
    if len(book.certificates)>=p.max_routes:return refuse("certificate_capacity")
    t._chemistry(receiver,commit_chemistry,commit_chemistry.tick)
    mods={fresh.start.first_action.module,fresh.start.frozen_action.module,es[-1].candidate.action.module}
    if (commit_chemistry.tick<=ticks[-1]+WINDOWS or not commit_chemistry.awake or commit_chemistry.f_mod<=0.
        or any(commit_chemistry.availability[m]<atlas.threshold_policy.min_availability for m in mods)):
        return refuse("consolidation_clock_or_chemistry")
    m=np.asarray([e.advantages for e in es[:nf]]);lo,hi=m.min(0),m.max(0)
    if np.any(hi-lo>p.max_fit_width) or min(lo[-1])-p.prediction_slack<p.min_gain:
        return refuse("unstable_fit")
    for e in es[nf:nf+nh]+[es[-1]]:
        if np.any(np.asarray(e.advantages)<lo-p.prediction_slack) or np.any(np.asarray(e.advantages)>hi+p.prediction_slack):
            return refuse("prediction_miss")
    references=[g._reference(z.start,e.candidate) for z,e in zip(rows[:nf],es[:nf])]
    def dist(i,r):return g._route_distance(receiver,atlas,rows[i].start,es[i].candidate,r)
    extent,_,ref=min((max(dist(i,r) for i in range(nf)),r.identity,r) for r in references)
    radius=extent+p.radius_slack
    if not math.isfinite(radius) or radius>p.max_radius:return refuse("scattered_fit")
    if any(dist(i,ref)>radius for i in range(nf,len(rows))):return refuse("prediction_context_outside_radius")
    ref=replace(ref,radius=radius)
    cert=Certificate(ref,schedule,tuple(tuple(map(float,v)) for v in lo),tuple(tuple(map(float,v)) for v in hi),
                     commit_chemistry.tick,h._digest(book.identity,[(z.start.identity,z.observation.identity,z.targets) for z in rows],
                                                     asdict(commit_chemistry)))
    result=replace(book,tick=cert.tick,certificates=tuple(sorted(book.certificates+(cert,),key=lambda z:z.key)))
    validate_atlas(receiver,atlas,result)
    return result,Qualification("qualified",book.identity,result.identity,cert.identity,statuses)


@dataclass(frozen=True)
class Decision:
    status: str
    candidate: g.Candidate | None=None
    horizon: int | None=None
    score: float | None=None
    lower: tuple[float,...]=()
    certificate_id: str | None=None
    refusals: tuple[tuple[str,str],...]=()


def choose(receiver,atlas,graph,book,start,schedule,first,post):
    """Reproduce actual feedback; choose only measured context-covered routes.

    The selected horizon is the earliest supported sampled horizon, not the
    number of physical ticks actually simulated or a promised future outcome.
    """
    validate_atlas(receiver,atlas,book);validate_schedule(start,schedule)
    p=book.policy.planning
    if graph.policy!=p:raise ValueError("planning policy mismatch")
    g.validate_graph(receiver,atlas,graph);g.validate_start(receiver,atlas,start,p)
    if start.initial.tick<=max(book.tick,graph.tick):return Decision("stale_seed")
    if (len(first.frames)!=1 or first.vocabulary!=start.plan.vocabulary or
        first.restored_sha!=start.initial.anchor_sha or first.frames[0].status(start.first_action.zone)!="delivered"):
        return Decision("unqualified_seed_delivery")
    fresh=g.discover_after(receiver,atlas,start,first,post,applied=True,policy=p)
    accepted=[];refused=list(fresh.refusals);certs={q.key:q for q in book.certificates}
    for rank in range(len(fresh.candidates)):
        rd=g.select(receiver,atlas,graph,start,fresh,explore=True,exploration_rank=rank)
        q=rd.candidate
        if q is None:continue
        cert=certs.get(g._key(start,q)+(schedule.identity,))
        if cert is None:refused.append((q.identity,"uncertified_schedule"));continue
        if q.context.tick-cert.tick>p.max_age_ticks:
            refused.append((q.identity,"expired_certificate"));continue
        if g._route_distance(receiver,atlas,start,q,cert.reference)>cert.reference.radius:
            refused.append((q.identity,"outside_multiscale_context"));continue
        floors=np.min(np.asarray(cert.lower),axis=1)-p.prediction_slack
        # A horizon is supported only if every sampled later horizon remains
        # positive. A short flash followed by collapse cannot win.
        index=next((i for i in range(3) if min(floors[i:])>=p.min_gain),None)
        if index is None:refused.append((q.identity,"no_terminal_support"));continue
        horizon=HORIZONS[index]
        cost=q.cost+float(np.linalg.norm(start.first_action.native_delta)/np.linalg.norm(start.initial.cue))
        score=float(min(floors[index:])-book.policy.dose_penalty*cost-book.policy.delay_penalty*(horizon-1))
        if score<=0:refused.append((q.identity,"net_evidence_below_cost"));continue
        accepted.append((-score,horizon,q.cost,q.entry_id,q,cert,tuple(map(float,floors))))
    if not accepted:return Decision("abstain_no_certified_foresight",refusals=tuple(refused))
    neg,horizon,_,_,q,cert,lo=min(accepted,key=lambda z:z[:4])
    return Decision("certified_foresight",q,horizon,-neg,lo,cert.identity,tuple(refused))


def export_atlas(receiver,atlas,book):
    """JSON snapshot, bound to exact HMT5 revision, with content integrity."""
    validate_atlas(receiver,atlas,book)
    body=dict(schema=SCHEMA,receiver_id=book.receiver_id,atlas_sha=book.atlas_sha,origin=book.origin,
              tick=book.tick,policy=t._json_data(book.policy),
              certificates=[t._json_data(q) for q in book.certificates])
    return dict(body,sha256=h._digest(body))


def restore_atlas(receiver,atlas,payload,*,origin="native"):
    if not isinstance(payload,dict) or set(payload)!={"schema","receiver_id","atlas_sha","origin","tick",
                                                      "policy","certificates","sha256"}:
        raise ValueError("invalid multiscale snapshot envelope")
    body={k:v for k,v in payload.items() if k!="sha256"}
    if payload["schema"]!=SCHEMA or payload["origin"]!=origin or payload["sha256"]!=h._digest(body):
        raise ValueError("multiscale snapshot integrity/origin mismatch")
    pol=dict(payload["policy"]);pol["planning"]=g.Policy(**pol["planning"]);policy=Policy(**pol)
    if len(payload["certificates"])>policy.planning.max_routes:
        raise ValueError("multiscale snapshot capacity")
    certs=[]
    for row in payload["certificates"]:
        q=dict(row);r=dict(q["reference"])
        for k in ("initial","fresh"):
            ctx=dict(r[k]);ctx["chemistry"]=a.ResonanceChemistry(**ctx["chemistry"])
            ctx["previous_frame"]=h.EventFrame(**ctx["previous_frame"]);r[k]=x.Context(**ctx)
        r["key"]=tuple(r["key"][:6])+(tuple(r["key"][6]),)
        for k in ("lower","upper","mean"):r[k]=tuple(r[k])
        q["reference"]=g.Route(**r)
        for k in ("lower","upper"):q[k]=tuple(tuple(v) for v in q[k])
        certs.append(Certificate(**q))
    book=Atlas(payload["receiver_id"],payload["atlas_sha"],payload["origin"],payload["tick"],policy,tuple(certs))
    validate_atlas(receiver,atlas,book)
    return book
