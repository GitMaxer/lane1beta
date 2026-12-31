"""HMT-7: closed-loop harmonic trajectory qualification.

The first decision is an HMT-6 seed; the second is newly derived from
observed post-first Mesh delivery, actual owner chemistry and HMT-2's
one-tick transport. No future target is used to discover or rank actions.
A third untouched decision measures the complete policy's downstream effect.
Only one physical tick/window is admitted in this stage.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import math
import numpy as np

from . import predictive_harmonic_composition as c
from . import contextual_harmonic_atlas as x
from . import threshold_harmonic_plasticity as t
from . import native_causal_resonance as h
from . import adaptive_harmonic_morphogenesis as a

ARMS=("base","sham","first_only","frozen","adaptive","feedback_only")
SCHEMA="hmt7-adaptive-trajectory-v1"


@dataclass(frozen=True)
class Policy:
    max_inputs: int=8
    max_routes: int=64
    max_trials_per_panel: int=8
    min_trials: int=2
    max_total_relative_norm: float=.15
    max_native_norm: float=1.
    min_gain: float=.001
    protection_slack: float=1e-6
    prediction_slack: float=.002
    max_fit_width: float=.025
    max_radius: float=.10
    radius_slack: float=.01
    max_age_ticks: int=2048

    def __post_init__(self):
        for k,lo,hi in (("max_inputs",1,16),("max_routes",1,256),("min_trials",2,32),
                         ("max_trials_per_panel",2,32),("max_age_ticks",1,2**31)):
            v=a._int(getattr(self,k),k,lo)
            if v>hi: raise ValueError("planning budget: "+k)
            object.__setattr__(self,k,v)
        for k in ("max_total_relative_norm","min_gain","prediction_slack","max_fit_width",
                  "max_radius","radius_slack"):
            object.__setattr__(self,k,a._real(getattr(self,k),k,h.EPS,1.))
        object.__setattr__(self,"max_native_norm",a._real(self.max_native_norm,"transport cap",h.EPS))
        object.__setattr__(self,"protection_slack",a._real(self.protection_slack,"retention",0.,self.min_gain*.5))
        if self.min_trials>self.max_trials_per_panel or self.radius_slack>self.max_radius:
            raise ValueError("inconsistent planning policy")


def _bins(bins):
    q=a.h._canonical_bins(bins)
    if q.shape!=(h.M,a.K): raise ValueError("one canonical source SDR required")
    return a._ro(q)


def _modules(modules):
    ms=tuple(a._int(m,"role module") for m in modules)
    if not ms or ms!=tuple(sorted(set(ms))) or max(ms)>=h.M:
        raise ValueError("explicit canonical role module set required")
    return ms


def _state_sha(s):
    return h._digest(t._json_data(s))


def _role_sha(law):
    return h._digest(t._json_data(law))


@dataclass(frozen=True)
class Start:
    plan: c.Plan
    first: int  # index into HMT-6's canonical pair; chosen before execution
    before: a.ResonanceState
    state: a.ResonanceState
    receipt: a.ResonanceStepReceipt
    role: a.RoleTransportTicket
    modules: tuple[int,...]
    source_token: int
    source_bins: np.ndarray
    seed_policy: c.CompositionPolicy=c.CompositionPolicy()

    def __post_init__(self):
        v=a._int(self.first,"seed direction")
        if v not in (0,1): raise ValueError("one seed direction required")
        object.__setattr__(self,"first",v)
        object.__setattr__(self,"modules",_modules(self.modules))
        object.__setattr__(self,"source_token",a._int(self.source_token,"source token"))
        object.__setattr__(self,"source_bins",_bins(self.source_bins))

    @property
    def initial(self): return self.plan.queries[self.first].context
    @property
    def first_action(self): return self.plan.actions[self.first]
    @property
    def frozen_action(self): return self.plan.actions[1-self.first]
    @property
    def identity(self):
        return h._digest(self.plan.identity,self.first,_state_sha(self.before),_state_sha(self.state),
                asdict(self.receipt),_role_sha(self.role),self.modules,self.source_token,self.source_bins,
                asdict(self.seed_policy))


def validate_start(receiver,atlas,start,policy):
    if not isinstance(start,Start): raise ValueError("closed-loop seed required")
    c.validate_plan(receiver,atlas,start.plan,start.seed_policy)
    if start.plan.dwell!=1 or start.source_token not in start.plan.vocabulary:
        raise ValueError("one physical tick per window and registered source token required")
    if start.plan.cost>policy.max_total_relative_norm:
        raise ValueError("initial joint dose budget exceeded")
    q=start.initial
    a._same_clock(start.state,q.chemistry)
    a._transport(start.state,start.role,start.modules,np.ones(h.M,dtype=bool))
    for u in start.plan.queries:
        reproduced=x.capture_context(receiver,start.before,start.state,start.receipt,u.action,q.chemistry,
                        q.previous_frame,q.cue,anchor_sha=q.anchor_sha,origin=q.origin)
        if reproduced.identity!=u.context.identity:
            raise ValueError("seed HMT2 transition is not the bound HMT6 context")


def evolve(receiver,state,pre,post,frame,anchor,source_token,bins,role,modules):
    """One real-clock HMT2 step from the delivered-source observation.

    The canonical external token SDR is gated by observed Mesh delivery;
    this is not a reconstruction of firing neurons' semantic SDR.
    Unexposed => missing, exposed but not delivered => silent.
    """
    a._same_clock(state,pre);t._chemistry(receiver,post,state.tick+1)
    if (state.geometry!=receiver.geometry or state.zone_ids!=receiver.zones or
        not isinstance(frame,h.EventFrame) or frame.tick!=post.tick or
        max(receiver.zones)>=len(frame.zone_spikes) or
        np.any(frame.zone_spikes>len(frame.final_source)) or post.time_ms<=pre.time_ms):
        raise ValueError("fresh physical/HMT2 clock or geometry mismatch")
    h._label(anchor)
    bins=_bins(bins);modules=_modules(modules);token=a._int(source_token,"source token")
    a._transport(state,role,modules,np.ones(h.M,dtype=bool))
    status=np.asarray([a.MISSING if frame.status(z)=="unexposed" else
                       a.ACTIVE if frame.status(z)=="delivered" else a.SILENT
                       for z in receiver.zones],dtype=np.int64)
    allowed=tuple(m for m in modules if status[m]==a.ACTIVE)
    source=h._digest("hmt7-observed-source",state.last_source_id,frame.identity,anchor,
                      asdict(post),token,bins,_role_sha(role))
    ev=a.ResonanceEvent(source,post.tick,post.time_ms,status,bins,receiver.owner)
    return a.advance_resonance(state,ev,pre,law=role if allowed else None,modules=allowed)


@dataclass(frozen=True)
class Candidate:
    context: x.Context
    original: h.PlaneAction
    entry_id: str
    gain: float
    action: h.PlaneAction
    strength: float  # HMT4 minimum measured local gain, NOT a trajectory prediction
    cost: float

    @property
    def identity(self):
        return h._digest(self.context.identity,self.original.identity,self.entry_id,self.gain,
                         self.action.identity,self.strength,self.cost)


@dataclass(frozen=True)
class Fresh:
    state: a.ResonanceState
    receipt: a.ResonanceStepReceipt
    frame_sha: str
    anchor: str
    candidates: tuple[Candidate,...]
    refusals: tuple[tuple[str,str],...]

    @property
    def identity(self):
        return h._digest(_state_sha(self.state),asdict(self.receipt),self.frame_sha,self.anchor,
                         [q.identity for q in self.candidates],self.refusals)


def discover(receiver,atlas,state,pre,post,frame,anchor,cue,source_token,bins,role,modules,*,
             origin,exclude=None,spent=0.,policy=Policy()):
    """Recompute fresh local deltas, then HMT5's actual contextual retrieval."""
    x._validate_atlas(receiver,atlas)
    if origin!=atlas.origin: raise ValueError("native/synthetic discovery cannot mix")
    v=h._array(cue,(h.DIM,));norm=float(np.linalg.norm(v))
    if norm<=h.EPS: raise ValueError("nonzero source cue required")
    spent=a._real(spent,"spent relative dose norm",0.,policy.max_total_relative_norm)
    after,receipt=evolve(receiver,state,pre,post,frame,anchor,source_token,bins,role,modules)
    actions=h.transport_actions(receiver,state,after,receipt,max_native_norm=policy.max_native_norm)
    refusals=[];out=[]
    if not actions: refusals.append(("transport","no_fresh_transport"))
    occupied=[]
    for q in actions:
        idx=q.module*h.P+q.plane
        if (q.module,q.plane)==exclude: refusals.append((q.identity,"first_plane_excluded"))
        elif not atlas.slots[idx]: refusals.append((q.identity,"empty_atlas_plane"))
        else: occupied.append(q)
    if len(occupied)>policy.max_inputs:
        return Fresh(after,receipt,frame.identity,anchor,(),tuple(refusals)+(("candidates","candidate_budget"),))
    for q in occupied:
        ctx=x.capture_context(receiver,state,after,receipt,q,post,frame,v,anchor_sha=anchor,origin=origin)
        read=x.retrieve(receiver,atlas,ctx,q,origin=origin)
        if read.action is None: refusals.append((q.identity,read.status));continue
        cost=float(np.linalg.norm(read.action.native_delta)/norm)
        if spent+cost>policy.max_total_relative_norm:
            refusals.append((q.identity,"remaining_norm_budget"));continue
        entry=next(e for e in atlas.slots[q.module*h.P+q.plane] if e.entry_id==read.entry_id)
        evidence=entry.plasticity.slots[q.module*h.P+q.plane]
        out.append(Candidate(ctx,q,read.entry_id,read.gain,read.action,evidence.min_observed_gain,cost))
    out.sort(key=lambda q:(q.action.module,q.action.plane,q.entry_id))
    return Fresh(after,receipt,frame.identity,anchor,tuple(out),tuple(refusals))


def discover_after(receiver,atlas,start,first,post,*,applied,policy):
    if len(first.frames)!=1: raise ValueError("one observed tick per window required")
    expected=start.initial.cue+(start.first_action.native_delta if applied else 0.)
    tol=max(h.EPS,1e-4*float(np.linalg.norm(start.first_action.native_delta))) if applied else 0.
    if np.linalg.norm(first.cue-expected)>tol:
        raise ValueError("fresh boundary must follow actual seed or baseline cue")
    spent=float(np.linalg.norm(start.first_action.native_delta)/np.linalg.norm(start.initial.cue)) if applied else 0.
    return discover(receiver,atlas,start.state,start.initial.chemistry,post,first.frames[0],first.end_sha,
         start.initial.cue,start.source_token,start.source_bins,start.role,start.modules,origin=start.plan.origin,
         exclude=(start.first_action.module,start.first_action.plane),spent=spent,policy=policy)


def _key(start,q):
    return (start.plan.entry_ids[start.first],start.plan.entry_ids[1-start.first],q.entry_id,
            start.source_token,h._digest(start.source_bins),_role_sha(start.role),start.modules)


@dataclass(frozen=True)
class Route:
    key: tuple
    initial: x.Context
    fresh: x.Context
    seed_pairs: tuple[np.ndarray,np.ndarray]  # ordered first, frozen
    fresh_pair: np.ndarray
    continuation: np.ndarray
    vocabulary: tuple[int,...]
    radius: float
    lower: tuple[float,float,float]
    upper: tuple[float,float,float]
    mean: tuple[float,float,float]
    tick: int
    evidence_sha: str

    def __post_init__(self):
        if len(self.seed_pairs)!=2: raise ValueError("two seed pair references required")
        object.__setattr__(self,"seed_pairs",tuple(h._array(v,(2,)) for v in self.seed_pairs))
        object.__setattr__(self,"fresh_pair",h._array(self.fresh_pair,(2,)))
        object.__setattr__(self,"continuation",h._array(self.continuation,(h.DIM,)))
        object.__setattr__(self,"vocabulary",c._vocab(self.vocabulary))

    @property
    def identity(self):
        return h._digest(self.key,self.initial.identity,self.fresh.identity,*self.seed_pairs,
                         self.fresh_pair,self.continuation,self.vocabulary,self.radius,self.lower,self.upper,
                         self.mean,self.tick,self.evidence_sha)


@dataclass(frozen=True)
class Graph:
    atlas_sha: str
    receiver_id: str
    origin: str
    tick: int
    policy: Policy
    routes: tuple[Route,...]

    @property
    def identity(self):
        return h._digest(self.atlas_sha,self.receiver_id,self.origin,self.tick,
                         asdict(self.policy),[r.identity for r in self.routes])


def initial_graph(receiver,atlas,*,policy=Policy()):
    x._validate_atlas(receiver,atlas)
    return Graph(atlas.identity,receiver.identity,atlas.origin,atlas.tick,policy,())


def _available(atlas):
    return {e.entry_id:e for slot in atlas.slots for e in slot}


def validate_graph(receiver,atlas,graph):
    x._validate_atlas(receiver,atlas)
    if (not isinstance(graph,Graph) or graph.atlas_sha!=atlas.identity or graph.receiver_id!=receiver.identity
        or graph.origin!=atlas.origin or graph.tick<atlas.tick or not isinstance(graph.policy,Policy)
        or len(graph.routes)>graph.policy.max_routes):
        raise ValueError("exact atlas revision and owner required")
    p=graph.policy;available=_available(atlas)
    keys=[r.key for r in graph.routes]
    if keys!=sorted(set(keys)): raise ValueError("noncanonical or duplicate trajectory routes")
    for r in graph.routes:
        if (len(r.key)!=7 or any(k not in available for k in r.key[:3]) or r.key[0]==r.key[1]
            or r.key[0]==r.key[2] or r.key[3] not in r.vocabulary
            or not atlas.tick<r.initial.tick<r.fresh.tick<r.tick<=graph.tick
            or r.fresh.tick!=r.initial.tick+1 or not 0.<r.radius<=p.max_radius
            or any(len(m)!=3 for m in (r.lower,r.upper,r.mean))
            or any(not all(math.isfinite(v) for v in (lo,hi,mid)) or lo-p.prediction_slack<p.min_gain
                   or not lo<=mid<=hi or hi-lo>p.max_fit_width for lo,hi,mid in zip(r.lower,r.upper,r.mean))
            or np.linalg.norm(r.continuation)<=h.EPS):
            raise ValueError("malformed trajectory certificate")
        if r.initial.origin!=graph.origin or r.fresh.origin!=graph.origin:
            raise ValueError("mixed route origin")
        for idx,ctx in ((0,r.initial),(2,r.fresh)):
            x._validate_context(receiver,ctx)
            e=available[r.key[idx]]
            if x._distance(receiver,ctx,e.prototype,atlas.policy)>e.radius:
                raise ValueError("route outside underlying atlas coverage")
        _modules(r.key[6])
        for lab in (*r.key[:3],r.key[4],r.key[5],r.evidence_sha):
            h._label(lab)
        for k,pair in zip(r.key[:3],(*r.seed_pairs,r.fresh_pair)):
            e=available[k].prototype
            if min(np.linalg.norm(pair),np.linalg.norm(receiver.maps[e.module,e.plane]@pair))<=h.EPS:
                raise ValueError("zero reference impulse")
    if graph.routes and graph.tick!=max(r.tick for r in graph.routes):
        raise ValueError("trajectory chronology mismatch")


def _pair_distance(receiver,action,pair):
    return max(c._cue_distance(action.harmonic_delta,pair),
               c._cue_distance(action.native_delta,receiver.maps[action.module,action.plane]@pair))


def _route_distance(receiver,atlas,start,q,r):
    if _key(start,q)!=r.key or start.plan.vocabulary!=r.vocabulary: return math.inf
    return max(x._distance(receiver,start.initial,r.initial,atlas.policy),
               x._distance(receiver,q.context,r.fresh,atlas.policy),
               c._cue_distance(start.plan.continuation,r.continuation),
               _pair_distance(receiver,start.first_action,r.seed_pairs[0]),
               _pair_distance(receiver,start.frozen_action,r.seed_pairs[1]),
               _pair_distance(receiver,q.action,r.fresh_pair))


@dataclass(frozen=True)
class Decision:
    status: str
    candidate: Candidate | None=None
    route_id: str | None=None
    prediction: tuple[float,float,float] | None=None
    refusals: tuple[tuple[str,str],...]=()

    @property
    def identity(self):
        return h._digest(self.status,None if self.candidate is None else self.candidate.identity,
                        self.route_id,self.prediction,self.refusals)


def select(receiver,atlas,graph,start,fresh,*,explore=False,exploration_rank=0):
    """Exploration is explicit; certified mode never falls back to heuristics."""
    validate_graph(receiver,atlas,graph)
    if type(explore) is not bool: raise ValueError("explicit exploration mode")
    rank=a._int(exploration_rank,"predeclared exploration rank")
    if rank>=graph.policy.max_inputs or (not explore and rank!=0):
        raise ValueError("exploration rank exceeds policy or certified mode")
    if (not isinstance(fresh,Fresh) or fresh.state.tick!=start.initial.tick+1
        or fresh.receipt.tick!=fresh.state.tick or fresh.state.owner_id!=receiver.owner
        or fresh.state.last_source_id!=fresh.receipt.source_id or fresh.state.geometry!=receiver.geometry
        or fresh.state.zone_ids!=receiver.zones):
        raise ValueError("fresh discovery is not at post-seed boundary")
    if len(fresh.candidates)>graph.policy.max_inputs or len({(q.action.module,q.action.plane) for q in fresh.candidates})!=len(fresh.candidates):
        raise ValueError("invalid fresh candidate set")
    for q in fresh.candidates:
        if (q.context.tick!=fresh.state.tick or q.context.anchor_sha!=fresh.anchor
            or q.context.previous_frame.identity!=fresh.frame_sha or q.context.source_id!=fresh.receipt.source_id
            or q.context.chemistry.time_ms!=fresh.state.time_ms or q.context.status!=fresh.receipt.status
            or not np.array_equal(q.context.cue,start.initial.cue)
            or not np.array_equal(q.context.harmonics,np.asarray(fresh.state.coordinates).reshape(h.M,h.P,2))
            or not np.array_equal(q.context.pair_error,fresh.state.pair_error_bound)
            or (q.action.module,q.action.plane)==(start.first_action.module,start.first_action.plane)):
            raise ValueError("candidate not bound to fresh observation")
        rd=x.retrieve(receiver,atlas,q.context,q.original,origin=graph.origin)
        if rd.action is None or rd.action.identity!=q.action.identity or rd.entry_id!=q.entry_id or rd.gain!=q.gain:
            raise ValueError("candidate does not reproduce atlas read")
        entry=_available(atlas)[q.entry_id]
        ev=entry.plasticity.slots[q.action.module*h.P+q.action.plane]
        if q.strength!=ev.min_observed_gain or q.cost!=float(np.linalg.norm(q.action.native_delta)/np.linalg.norm(q.context.cue)):
            raise ValueError("candidate ranking evidence mismatch")
    if start.initial.tick<=graph.tick: return Decision("stale_seed")
    if not fresh.candidates: return Decision("abstain_no_fresh_candidate",refusals=fresh.refusals)
    if explore:
        ordered=sorted(fresh.candidates,key=lambda q:(-q.strength,q.cost,q.entry_id))
        if rank>=len(ordered): return Decision("abstain_exploration_rank_unavailable",refusals=fresh.refusals)
        return Decision("exploration_candidate",ordered[rank],refusals=fresh.refusals)
    rmap={r.key:r for r in graph.routes};accepted=[];refused=list(fresh.refusals);p=graph.policy
    for q in fresh.candidates:
        route=rmap.get(_key(start,q))
        if route is None: refused.append((q.identity,"uncertified_transition"));continue
        if q.context.tick-route.tick>p.max_age_ticks:
            refused.append((q.identity,"expired_transition"));continue
        d=_route_distance(receiver,atlas,start,q,route)
        if d>route.radius:
            refused.append((q.identity,"outside_transition_context"));continue
        lower=min(v-p.prediction_slack for v in route.lower)
        accepted.append((-lower,q.cost,q.entry_id,q,route))
    if not accepted: return Decision("abstain_no_certified_route",refusals=tuple(refused))
    _,_,_,q,r=min(accepted,key=lambda z:z[:3])
    return Decision("certified_candidate",q,r.identity,r.mean,tuple(refused))


def frozen_dose(receiver,atlas,start,post):
    q=start.plan.queries[1-start.first].action;gain=start.plan.gains[1-start.first]
    if c._dose_allowed(receiver,q,gain,post,start.initial.cue,atlas.threshold_policy):
        return start.frozen_action
    return None


@dataclass(frozen=True)
class Trace:
    windows: tuple[h.Arm,...]
    chemistry: tuple[a.ResonanceChemistry,...]
    fresh_sha: str
    decision_sha: str | None
    dose_id: str | None
    status: str

    @property
    def identity(self):
        return h._digest([w.identity for w in self.windows],[asdict(ch) for ch in self.chemistry],
                         self.fresh_sha,self.decision_sha,self.dose_id,self.status)


@dataclass(frozen=True)
class Observation:
    origin: str
    start_sha: str
    graph_sha: str
    explore: bool
    traces: tuple[Trace,...]
    exploration_rank: int=0

    @property
    def identity(self):
        return h._digest(self.origin,self.start_sha,self.graph_sha,self.explore,self.exploration_rank,[r.identity for r in self.traces])


@dataclass(frozen=True)
class Assessment:
    status: str
    candidate: Candidate | None=None
    metrics: tuple[float,float,float] | None=None
    final_margins: tuple[float,...] | None=None
    end_tick: int | None=None


def _same_dose(q,r):
    if q is None or r is None: return q is r
    return ((q.module,q.plane)==(r.module,r.plane) and
       np.linalg.norm(q.native_delta-r.native_delta)<=max(h.EPS,1e-4*max(
                    np.linalg.norm(q.native_delta),np.linalg.norm(r.native_delta))))


def _local_boundary(f,b,zones):
    if (f.phase!="awake" or b.phase!="awake" or f.active_zones!=b.active_zones
        or f.final_source.shape!=b.final_source.shape or f.zone_spikes.shape!=b.zone_spikes.shape):
        return False
    # Nonlocal source tags and raw spike counts may not change; local
    # empty/recurrent <-> delivered transitions are allowed in acted zones.
    if any(f.zone_spikes[z]!=b.zone_spikes[z] for z in range(len(f.zone_spikes)) if z not in zones):
        return False
    for u,v in zip(f.final_source,b.final_source):
        if u==v: continue
        if (u>=0 and u not in zones) or (v>=0 and v not in zones) or (u<0 and v<0):
            return False
    return True


def assess(receiver,atlas,graph,start,observed,*,targets):
    """Audit the entire policy, recomputing fresh transport and selection."""
    validate_graph(receiver,atlas,graph);p=graph.policy;validate_start(receiver,atlas,start,p)
    if (not isinstance(observed,Observation) or observed.origin!=graph.origin or
        observed.start_sha!=start.identity or observed.graph_sha!=graph.identity or type(observed.explore) is not bool):
        raise ValueError("observation not bound to seed, graph and mode")
    tr=observed.traces;ctx=start.initial;tick=ctx.tick;vocab=start.plan.vocabulary
    rank=a._int(observed.exploration_rank,"predeclared exploration rank")
    if rank>=p.max_inputs or (not observed.explore and rank!=0): raise ValueError("invalid exploration rank")
    targets=tuple(a._int(v,"post observation target") for v in targets)
    if len(targets)!=3 or any(v not in vocab for v in targets): raise ValueError("three registered targets required")
    if len(tr)!=6 or any(not isinstance(r,Trace) or len(r.windows)!=3 or len(r.chemistry)!=3 for r in tr):
        return Assessment("incomplete_controls")
    if tr[0].identity!=tr[1].identity: return Assessment("sham_mismatch")
    for group in ((0,1,5),(2,3,4)):
        base=tr[group[0]]
        for k in group[1:]:
            if (tr[k].windows[0].identity!=base.windows[0].identity or
                tr[k].chemistry[:2]!=base.chemistry[:2] or tr[k].fresh_sha!=base.fresh_sha):
                return Assessment("prefix_mismatch")
    # HMT7 compares identical seed history for first/frozen/adaptive and
    # separately recomputes feedback in a no-first control.
    margins=[];choices=[];doses=[];statuses=[]
    for j,r in enumerate(tr):
        applied=j in (2,3,4);first=r.windows[0]
        if first.start_sha!=tr[0].windows[0].start_sha or r.chemistry[0]!=ctx.chemistry:
            return Assessment("unmatched_initial_anchor")
        fresh=discover_after(receiver,atlas,start,first,r.chemistry[1],applied=applied,policy=p)
        if fresh.identity!=r.fresh_sha: return Assessment("fresh_transition_mismatch")
        rd=select(receiver,atlas,graph,start,fresh,explore=observed.explore,exploration_rank=observed.exploration_rank) if j in (4,5) else None
        dose=frozen_dose(receiver,atlas,start,r.chemistry[1]) if j==3 else (
             rd.candidate.action if rd is not None and rd.candidate is not None else None)
        status=("frozen" if dose is not None else "frozen_closed") if j==3 else (
            rd.status if rd is not None else "no_second_dose")
        if (r.decision_sha!=(None if rd is None else rd.identity) or
            r.dose_id!=(None if dose is None else dose.identity) or r.status!=status):
            return Assessment("selection_mismatch")
        choices.append(rd);doses.append(dose);statuses.append(status)
        row=[]
        for k,(w,ch) in enumerate(zip(r.windows,r.chemistry)):
            t._chemistry(receiver,ch,tick+k)
            if (w.vocabulary!=vocab or w.restored_sha!=ctx.anchor_sha or len(w.frames)!=1 or
                w.frames[0].tick!=tick+k+1 or (k and w.start_sha!=r.windows[k-1].end_sha)):
                return Assessment("unmatched_chain")
            if not ch.awake or (k and ch.time_ms<=r.chemistry[k-1].time_ms):
                return Assessment("chemistry_clock_or_sleep")
            q=start.first_action if k==0 and applied else dose if k==1 else None
            expected=start.plan.continuation if k==2 else ctx.cue
            if q is None:
                if not np.array_equal(w.cue,expected): return Assessment("unexpected_impulse")
            elif np.linalg.norm(w.cue-expected-q.native_delta)>max(h.EPS,1e-4*np.linalg.norm(q.native_delta)):
                return Assessment("unmatched_impulse")
            f=w.frames[0]
            if not np.any(f.final_source>=0): return Assessment("eventless_window")
            if q is not None and f.status(q.zone)!="delivered": return Assessment("local_delivery_missing")
            ix=vocab.index(targets[k]);row.append(float(w.scores[ix]-max(w.scores[i] for i in range(len(vocab)) if i!=ix)))
        margins.append(row)
    # Any identical physical prefix (including abstention) must reproduce
    # every window and the predose state, not just the first decision.
    for i,branch in enumerate(tr):
        for other in tr[:i]:
            for k in range(3):
                w,v=branch.windows[k],other.windows[k]
                if w.start_sha!=v.start_sha or branch.chemistry[k]!=other.chemistry[k]:
                    return Assessment("prefix_mismatch")
                if not np.array_equal(w.cue,v.cue): break
                if w.identity!=v.identity: return Assessment("prefix_mismatch")
    for k in range(3):
        zones={start.first_action.zone}
        if k>0: zones.update(q.zone for q in doses if q is not None)
        for r in tr:
            if not _local_boundary(r.windows[k].frames[0],tr[0].windows[k].frames[0],zones):
                return Assessment("nonlocal_event_boundary")
    m=np.asarray(margins);y=m[:,2]
    selected=choices[4].candidate;control=choices[5].candidate
    metrics=tuple(map(float,(y[4]-y[3],y[4]-y[2],y[4]-y[5])))
    result=lambda s:Assessment(s,selected,metrics,tuple(map(float,y)),tick+3)
    if not np.isfinite(m).all(): return Assessment("nonfinite_margin")
    if statuses[3]!="frozen": return result("frozen_unavailable")
    if selected is None: return result("adaptive_abstention")
    if _same_dose(selected.action,doses[3]): return result("no_morphogenesis")
    if np.any(m[4]-m[0]<-p.protection_slack): return result("retention_harm")
    if _same_dose(selected.action,None if control is None else control.action):
        return result("no_feedback_dependence")
    if min(metrics)<p.min_gain: return result("no_adaptive_advantage")
    return result("adaptive_trajectory_positive")


@dataclass(frozen=True)
class Case:
    start: Start
    observation: Observation
    targets: tuple[int,int,int]


@dataclass(frozen=True)
class Qualification:
    status: str
    before_sha: str
    after_sha: str
    route_id: str | None=None
    case_statuses: tuple[str,...]=()


def _reference(start,q,radius=0.,lower=(0.,)*3,upper=(0.,)*3,mean=(0.,)*3,tick=0,evidence="fit"):
    return Route(_key(start,q),start.initial,q.context,(start.first_action.harmonic_delta,
       start.frozen_action.harmonic_delta),q.action.harmonic_delta,start.plan.continuation,
       start.plan.vocabulary,radius,lower,upper,mean,tick,evidence)


def qualify(receiver,atlas,graph,fit,held,protected,fresh,*,commit_chemistry):
    """Fit-only transition certificate, with independent held/fresh and retention."""
    validate_graph(receiver,atlas,graph);p=graph.policy;statuses=()
    def refuse(s): return graph,Qualification(s,graph.identity,graph.identity,case_statuses=statuses)
    fit,held,protected=tuple(fit),tuple(held),tuple(protected)
    if min(len(fit),len(held),len(protected))<p.min_trials: return refuse("insufficient_panels")
    if max(len(fit),len(held),len(protected))>p.max_trials_per_panel: return refuse("panel_budget")
    rows=fit+held+protected+(fresh,)
    if not all(isinstance(z,Case) and z.observation.explore is True for z in rows):
        return refuse("explicit_exploration_cases_required")
    if len({z.observation.exploration_rank for z in rows})!=1: return refuse("exploration_protocol_conflict")
    ticks=[z.start.initial.tick for z in rows]
    if (ticks!=sorted(set(ticks)) or ticks[0]<=graph.tick or any(u+3>=v for u,v in zip(ticks,ticks[1:]))
        or len({z.start.initial.source_id for z in rows})!=len(rows)
        or len({z.start.initial.anchor_sha for z in rows})!=len(rows)):
        return refuse("nonindependent_or_overlapping")
    ev=[assess(receiver,atlas,graph,z.start,z.observation,targets=z.targets) for z in rows]
    statuses=tuple(q.status for q in ev)
    nf,nh=len(fit),len(held);learn=ev[:nf+nh]+[ev[-1]]
    if any(q.status!="adaptive_trajectory_positive" for q in learn): return refuse("nonpositive_learning_panel")
    if any(q.candidate is None for q in ev): return refuse("missing_candidate")
    key=_key(rows[0].start,ev[0].candidate)
    if any(_key(z.start,e.candidate)!=key or z.start.plan.vocabulary!=rows[0].start.plan.vocabulary
           for z,e in zip(rows,ev)): return refuse("transition_conflict")
    if any(r.key==key for r in graph.routes): return refuse("route_already_qualified")
    if len(graph.routes)>=p.max_routes: return refuse("route_capacity")
    t._chemistry(receiver,commit_chemistry,commit_chemistry.tick)
    mods={fresh.start.first_action.module,fresh.start.frozen_action.module,ev[-1].candidate.action.module}
    if (commit_chemistry.tick<=ticks[-1]+3 or not commit_chemistry.awake or commit_chemistry.f_mod<=0.
        or any(commit_chemistry.availability[m]<atlas.threshold_policy.min_availability for m in mods)):
        return refuse("consolidation_clock_or_chemistry")
    m=np.asarray([q.metrics for q in ev[:nf]])
    lo,hi,mean=m.min(0),m.max(0),m.mean(0)
    if np.any(hi-lo>p.max_fit_width) or np.any(lo-p.prediction_slack<p.min_gain):
        return refuse("unstable_prediction")
    for e in ev[nf:nf+nh]+[ev[-1]]:
        if np.any(np.asarray(e.metrics)<lo-p.prediction_slack) or np.any(np.asarray(e.metrics)>hi+p.prediction_slack):
            return refuse("prediction_miss")
    references=[_reference(z.start,e.candidate) for z,e in zip(rows[:nf],ev[:nf])]
    def dist(i,r): return _route_distance(receiver,atlas,rows[i].start,ev[i].candidate,r)
    extent,_,prototype=min((max(dist(i,r) for i in range(nf)),r.identity,r) for r in references)
    radius=extent+p.radius_slack
    if not math.isfinite(radius) or radius>p.max_radius: return refuse("scattered_fit")
    if any(dist(i,prototype)>radius for i in (*range(nf,nf+nh),len(rows)-1)):
        return refuse("prediction_context_outside_radius")
    for i in range(nf+nh,len(rows)-1):
        if ev[i].status not in ("adaptive_trajectory_positive","no_adaptive_advantage") or dist(i,prototype)>radius:
            return refuse("protected_retention_or_coverage")
    cert=replace(prototype,radius=radius,lower=tuple(map(float,lo)),upper=tuple(map(float,hi)),
        mean=tuple(map(float,mean)),tick=commit_chemistry.tick,
        evidence_sha=h._digest(graph.identity,[(z.start.identity,z.observation.identity,z.targets) for z in rows],
                              asdict(commit_chemistry)))
    result=replace(graph,tick=commit_chemistry.tick,routes=tuple(sorted(graph.routes+(cert,),key=lambda z:z.key)))
    validate_graph(receiver,atlas,result)
    return result,Qualification("qualified",graph.identity,result.identity,cert.identity,statuses)


def export_graph(receiver,atlas,graph):
    validate_graph(receiver,atlas,graph)
    body=dict(schema=SCHEMA,atlas_sha=graph.atlas_sha,receiver_id=graph.receiver_id,origin=graph.origin,
              tick=graph.tick,policy=t._json_data(graph.policy),routes=[t._json_data(r) for r in graph.routes])
    return dict(body,sha256=h._digest(body))


def restore_graph(receiver,atlas,payload,*,origin="native"):
    if not isinstance(payload,dict) or set(payload)!={"schema","atlas_sha","receiver_id","origin","tick","policy","routes","sha256"}:
        raise ValueError("invalid trajectory graph envelope")
    body={k:v for k,v in payload.items() if k!="sha256"}
    if payload["schema"]!=SCHEMA or payload["origin"]!=origin or payload["sha256"]!=h._digest(body):
        raise ValueError("trajectory snapshot integrity/origin mismatch")
    routes=[]
    for row in payload["routes"]:
        r=dict(row)
        for k in ("initial","fresh"):
            q=dict(r[k]);q["chemistry"]=a.ResonanceChemistry(**q["chemistry"])
            q["previous_frame"]=h.EventFrame(**q["previous_frame"]);r[k]=x.Context(**q)
        r["key"]=tuple(r["key"][:6])+(tuple(r["key"][6]),)
        for k in ("lower","upper","mean"): r[k]=tuple(r[k])
        routes.append(Route(**r))
    graph=Graph(payload["atlas_sha"],payload["receiver_id"],payload["origin"],payload["tick"],
                Policy(**payload["policy"]),tuple(routes))
    validate_graph(receiver,atlas,graph)
    return graph
