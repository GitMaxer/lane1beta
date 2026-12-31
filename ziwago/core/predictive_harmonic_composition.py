"""HMT-6: ordered, evidence-qualified composition of contextual engrams.

A bounded graph of two-impulse trajectories, not a decoder or a new training
path. Two fixed windows use the same cue; a third receives no intervention.
Eight arms isolate position-specific singles, order, and interaction. All
labels enter after the observed decisions. Native and synthetic never mix.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from itertools import combinations
import math
import numpy as np

from . import contextual_harmonic_atlas as x
from . import threshold_harmonic_plasticity as t
from . import native_causal_resonance as h
from . import adaptive_harmonic_morphogenesis as a

# Index 0 = base, 1 = A, 2 = B. Last window is always untouched.
SCHEDULES = ((0,0,0),(0,0,0),(1,0,0),(0,2,0),(2,0,0),(0,1,0),(1,2,0),(2,1,0))
ARMS = ("base","sham","A_first","B_second","B_first","A_second","AB","BA")
SCHEMA = "hmt6-predictive-composition-v1"


@dataclass(frozen=True)
class CompositionPolicy:
    max_inputs: int = 8
    max_edges: int = 64
    min_trials: int = 2
    max_trials_per_panel: int = 8
    min_gain: float = .001
    protection_slack: float = 1e-6
    prediction_slack: float = .002
    max_fit_width: float = .025
    max_radius: float = .1
    radius_slack: float = .01
    max_total_relative_norm: float = .15
    max_age_ticks: int = 2048

    def __post_init__(self):
        for k,lo,hi in (("max_inputs",2,16),("max_edges",1,256),("min_trials",2,32),
                         ("max_age_ticks",1,2**31),("max_trials_per_panel",2,32)):
            v=a._int(getattr(self,k),k,lo)
            if v>hi: raise ValueError("composition policy bound: "+k)
            object.__setattr__(self,k,v)
        for k in ("min_gain","prediction_slack","max_fit_width","max_radius",
                  "radius_slack","max_total_relative_norm"):
            object.__setattr__(self,k,a._real(getattr(self,k),k,h.EPS,1.))
        object.__setattr__(self,"protection_slack",a._real(self.protection_slack,
            "retention slack",0.,self.min_gain*.5))
        if self.min_trials>self.max_trials_per_panel: raise ValueError("trial budget below minimum")
        if self.radius_slack>self.max_radius:
            raise ValueError("composition radius slack exceeds radius")


@dataclass(frozen=True)
class Query:
    context: x.Context
    action: h.PlaneAction


@dataclass(frozen=True)
class Plan:
    origin: str
    atlas_sha: str
    queries: tuple[Query,Query]
    entry_ids: tuple[str,str]
    gains: tuple[float,float]
    actions: tuple[h.PlaneAction,h.PlaneAction]
    continuation: np.ndarray
    vocabulary: tuple[int,...]
    dwell: int
    cost: float  # sum of relative cue norms, not ATP

    def __post_init__(self):
        object.__setattr__(self,"continuation",h._array(self.continuation,(h.DIM,)))
        object.__setattr__(self,"vocabulary",_vocab(self.vocabulary))
        object.__setattr__(self,"dwell",_dwell(self.dwell))

    @property
    def context(self): return self.queries[0].context

    @property
    def identity(self):
        return h._digest(self.origin,self.atlas_sha,
            [(q.context.identity,q.action.identity) for q in self.queries],
            self.entry_ids,self.gains,[q.identity for q in self.actions],
            self.continuation,self.vocabulary,self.dwell,self.cost)


def _same_boundary(c,d):
    # The two actions must have come from the SAME reproduced HMT2 transition,
    # not two arbitrary context descriptions or two unrelated native anchors.
    return (c.origin,c.receiver_id,c.source_id,c.tick,c.anchor_sha,c.harmonic_proof_sha,
            c.status,c.chemistry,c.previous_frame.identity)==(
            d.origin,d.receiver_id,d.source_id,d.tick,d.anchor_sha,d.harmonic_proof_sha,
            d.status,d.chemistry,d.previous_frame.identity) and all(
            np.array_equal(getattr(c,k),getattr(d,k)) for k in ("harmonics","pair_error","cue"))


@dataclass(frozen=True)
class Enumeration:
    plans: tuple[Plan,...]
    refusals: tuple[tuple[str,str],...]


def _vocab(values):
    vocab=tuple(a._int(v,"registered token ID") for v in values)
    if len(vocab)<2 or len(set(vocab))!=len(vocab): raise ValueError("complete unique ordered vocabulary required")
    return vocab


def _dwell(value):
    v=a._int(value,"physical ticks per decision",1)
    if v>64: raise ValueError("fixed physical horizon exceeds 64 ticks")
    return v


def propose(receiver,atlas,queries,continuation,*,vocabulary,dwell=1,origin="native",policy=CompositionPolicy()):
    """Target-free finite enumeration; no inferred or averaged impulse."""
    x._validate_atlas(receiver,atlas)
    qs=tuple(queries);vocab=_vocab(vocabulary);dwell=_dwell(dwell)
    if len(qs)>policy.max_inputs:
        raise ValueError("explicit composition candidate budget exceeded")
    c=h._array(continuation,(h.DIM,))
    if np.linalg.norm(c)<=h.EPS: raise ValueError("zero continuation")
    if not qs: return Enumeration((),())
    addresses=[]
    for q in qs:
        if not isinstance(q,Query): raise ValueError("raw atlas query required")
        x._validate_context(receiver,q.context)
        h.validate_action(receiver,q.action)
        if not _same_boundary(qs[0].context,q.context):
            raise ValueError("composition requires one exact common source boundary")
        addresses.append((q.action.module,q.action.plane))
    if len(set(addresses))!=len(qs): raise ValueError("duplicate local addresses")
    admitted=[];refused=[]
    for q in sorted(qs,key=lambda q:(q.action.module,q.action.plane)):
        rd=x.retrieve(receiver,atlas,q.context,q.action,origin=origin)
        if rd.action is None: refused.append((q.action.identity,rd.status));continue
        admitted.append((q,rd))
    plans=[]
    for (u,r),(v,s) in combinations(admitted,2):
        norm=float(np.linalg.norm(u.context.cue))
        cost=float((np.linalg.norm(r.action.native_delta)+np.linalg.norm(s.action.native_delta))/norm)
        if cost>policy.max_total_relative_norm:
            refused.append((h._digest(r.entry_id,s.entry_id),"joint_norm_budget"));continue
        plans.append(Plan(origin,atlas.identity,(u,v),(r.entry_id,s.entry_id),
                         (r.gain,s.gain),(r.action,s.action),c,vocab,dwell,cost))
    return Enumeration(tuple(plans),tuple(refused))


def validate_plan(receiver,atlas,plan,policy):
    if not isinstance(plan,Plan): raise ValueError("composition plan required")
    e=propose(receiver,atlas,plan.queries,plan.continuation,vocabulary=plan.vocabulary,dwell=plan.dwell,origin=plan.origin,policy=policy)
    if len(e.plans)!=1 or e.plans[0].identity!=plan.identity:
        raise ValueError("stale or unbound composition plan")


@dataclass(frozen=True)
class Trace:
    windows: tuple[h.Arm,...]
    chemistry: tuple[a.ResonanceChemistry,...]  # before each physical window

    @property
    def identity(self):
        return h._digest([w.identity for w in self.windows],[asdict(c) for c in self.chemistry])


@dataclass(frozen=True)
class Observation:
    origin: str
    receiver_id: str
    anchor_sha: str
    tick: int
    plan_sha: str
    traces: tuple[Trace,...]

    @property
    def identity(self):
        return h._digest(self.origin,self.receiver_id,self.anchor_sha,self.tick,
                         self.plan_sha,[z.identity for z in self.traces])


def _dose_allowed(receiver,original,gain,chem,cue,threshold):
    # A previous source impulse is replayed, never labelled as a fresh HMT2
    # rotation at the next clock. Only the chemistry/norm budget is rebased.
    q=replace(original,source_tick=chem.tick)
    return gain in t.plan_amplitudes(receiver,q,chem,
                         cue_norm=float(np.linalg.norm(cue)),policy=threshold).levels


@dataclass(frozen=True)
class Assessment:
    status: str
    direction: str | None = None
    # gain versus best alternative, factorial interaction, adjusted order gap
    metrics: tuple[float,float,float] | None = None
    final_margins: tuple[float,...] | None = None
    end_tick: int | None = None


def assess(receiver,atlas,plan,observation,*,targets,policy=CompositionPolicy()):
    """Complete raw matched 8-arm/3-window contrast. No targets in forward."""
    validate_plan(receiver,atlas,plan,policy)
    c=plan.context;o=observation
    if (not isinstance(o,Observation) or (o.origin,o.receiver_id,o.anchor_sha,o.tick,o.plan_sha)
            !=(plan.origin,receiver.identity,c.anchor_sha,c.tick,plan.identity)):
        raise ValueError("composition observation not bound to plan")
    if len(o.traces)!=len(SCHEDULES) or any(
        not isinstance(z,Trace) or len(z.windows)!=3 or len(z.chemistry)!=3 for z in o.traces):
        return Assessment("incomplete_factorial")
    initial=o.traces[0].windows[0]
    dwell=len(initial.frames);vocab=initial.vocabulary
    if vocab!=plan.vocabulary: return Assessment("vocabulary_changed")
    if dwell!=plan.dwell: return Assessment("horizon_changed")
    targets=tuple(a._int(v,"post-observation target") for v in targets)
    if len(targets)!=3 or any(v not in vocab for v in targets):
        raise ValueError("three post-observation targets in registered vocabulary required")
    if o.traces[0].identity!=o.traces[1].identity:
        return Assessment("sham_mismatch")
    margins=[]
    for j,(trace,schedule) in enumerate(zip(o.traces,SCHEDULES)):
        previous=None;previous_chem=None;row=[]
        for k,(w,ch,dose) in enumerate(zip(trace.windows,trace.chemistry,schedule)):
            tick=c.tick+k*dwell
            t._chemistry(receiver,ch,tick)
            if k==0 and ch!=c.chemistry: return Assessment("unmatched_initial_chemistry")
            if previous_chem is not None and ch.time_ms<=previous_chem.time_ms: return Assessment("unmatched_chemistry_clock")
            if not ch.awake: return Assessment("chemistry_closed")
            if (w.vocabulary!=vocab or w.restored_sha!=c.anchor_sha or
                len(w.frames)!=dwell or tuple(f.tick for f in w.frames)!=tuple(range(tick+1,tick+dwell+1))
                or w.start_sha!=(initial.start_sha if previous is None else previous.end_sha)):
                return Assessment("unmatched_chain")
            base=c.cue if k<2 else plan.continuation
            delta=np.zeros(h.DIM) if dose==0 else plan.actions[dose-1].native_delta
            if dose==0:
                if not np.array_equal(w.cue,base): return Assessment("unexpected_impulse")
            else:
                if np.linalg.norm(w.cue-base-delta)>max(h.EPS,1e-4*float(np.linalg.norm(delta))):
                    return Assessment("unmatched_impulse")
                if not _dose_allowed(receiver,plan.queries[dose-1].action,plan.gains[dose-1],
                        ch,base,atlas.threshold_policy):
                    return Assessment("chemistry_closed")
            # No cross-route interpolation. Each window must match baseline
            # exposure and actual delivered-source identities. Local spikes
            # and activity may differ; no attribution to a hidden causal path.
            baseframes=o.traces[0].windows[k].frames
            for f,b in zip(w.frames,baseframes):
                if (f.phase!="awake" or f.active_zones!=b.active_zones or
                    f.zone_spikes.shape!=b.zone_spikes.shape or
                    f.final_source.shape!=b.final_source.shape or
                    not np.array_equal(f.final_source,b.final_source)):
                    return Assessment("event_boundary")
            if not any(np.any(f.final_source>=0) for f in w.frames):
                return Assessment("eventless_window")
            if dose and not any(f.status(plan.actions[dose-1].zone)=="delivered" for f in w.frames):
                return Assessment("missing_local_delivery")
            ix=vocab.index(targets[k])
            row.append(float(w.scores[ix]-max(w.scores[i] for i in range(len(vocab)) if i!=ix)))
            previous=w;previous_chem=ch
        margins.append(row)
    # Exact shared history for controls that have identical prefix actions.
    for i,si in enumerate(SCHEDULES):
        for j,sj in enumerate(SCHEDULES[:i]):
            for k in range(3):
                if (o.traces[i].windows[k].start_sha!=o.traces[j].windows[k].start_sha or
                    o.traces[i].chemistry[k]!=o.traces[j].chemistry[k]):
                    return Assessment("prefix_mismatch")
                if si[:k+1]!=sj[:k+1]: break
                if o.traces[i].windows[k].identity!=o.traces[j].windows[k].identity:
                    return Assessment("prefix_mismatch")
    m=np.asarray(margins);y=m[:,2]
    base,_,af,bs,bf,ase,ab,ba=y
    iab=ab-af-bs+base;iba=ba-bf-ase+base
    if not np.isfinite(m).all(): return Assessment("nonfinite_margin")
    # Position-specific singles subtract temporal-position effects. Both raw
    # superiority and interaction contrast must favor the same order.
    direction="AB" if ab>=ba else "BA"
    idx=6 if direction=="AB" else 7
    gain=float(y[idx]-max(y[j] for j in (0,2,3,4,5,7 if idx==6 else 6)))
    inter=float(iab if idx==6 else iba);order=float(iab-iba if idx==6 else iba-iab)
    metrics=(gain,inter,order)
    out=lambda status: Assessment(status,direction,metrics,tuple(map(float,y)),c.tick+3*dwell)
    if np.any(m[idx]-m[0]<-policy.protection_slack): return out("retention_harm")
    if min(metrics)<policy.min_gain: return out("no_compositional_advantage")
    return out("ordered_synergy")


@dataclass(frozen=True)
class Case:
    plan: Plan
    observation: Observation
    targets: tuple[int,int,int]


@dataclass(frozen=True)
class Edge:
    entry_ids: tuple[str,str]
    direction: str
    prototype: x.Context
    second_prototype: x.Context
    continuation: np.ndarray
    vocabulary: tuple[int,...]
    dwell: int
    impulses: tuple[np.ndarray,np.ndarray]  # realized local harmonic pairs
    radius: float
    lower: tuple[float,float,float]
    upper: tuple[float,float,float]
    prediction: tuple[float,float,float]
    tick: int
    evidence_sha: str

    def __post_init__(self):
        object.__setattr__(self,"continuation",h._array(self.continuation,(h.DIM,)))
        object.__setattr__(self,"vocabulary",_vocab(self.vocabulary))
        object.__setattr__(self,"dwell",_dwell(self.dwell))
        if len(self.impulses)!=2: raise ValueError("two local reference impulses required")
        object.__setattr__(self,"impulses",tuple(h._array(v,(2,)) for v in self.impulses))

    @property
    def identity(self):
        return h._digest(self.entry_ids,self.direction,self.prototype.identity,self.second_prototype.identity,self.continuation,self.vocabulary,self.dwell,self.impulses[0],self.impulses[1],
                         self.radius,self.lower,self.upper,self.prediction,self.tick,self.evidence_sha)


@dataclass(frozen=True)
class Graph:
    atlas_sha: str
    receiver_id: str
    origin: str
    tick: int
    policy: CompositionPolicy
    edges: tuple[Edge,...]

    @property
    def identity(self):
        return h._digest(self.atlas_sha,self.receiver_id,self.origin,self.tick,
                         asdict(self.policy),[e.identity for e in self.edges])


def initial_graph(receiver,atlas,*,policy=CompositionPolicy()):
    x._validate_atlas(receiver,atlas)
    return Graph(atlas.identity,receiver.identity,atlas.origin,atlas.tick,policy,())


def _cue_distance(u,v):
    nu,nv=np.linalg.norm(u),np.linalg.norm(v)
    if min(nu,nv)<=h.EPS: return math.inf
    return max(float(np.linalg.norm(u/nu-v/nv))/2.,abs(math.log(nu)-math.log(nv)))


def _distance(receiver,atlas,c,u,d,v):
    dc=x.context_distance(receiver,c,d,policy=atlas.policy)
    return math.inf if dc.value is None else max(dc.value,_cue_distance(u,v))


def _plan_distance(receiver,atlas,plan,context,continuation,impulses):
    d=_distance(receiver,atlas,plan.context,plan.continuation,context,continuation)
    for act,ref in zip(plan.actions,impulses):
        # Preserve angle and amplitude independently in each 2D harmonic
        # plane and in its actual native differential (fixed receiver map).
        d=max(d,_cue_distance(act.harmonic_delta,ref),
              _cue_distance(act.native_delta,receiver.maps[act.module,act.plane]@ref))
    return d


def _validate_graph(receiver,atlas,graph):
    x._validate_atlas(receiver,atlas)
    if (not isinstance(graph,Graph) or graph.atlas_sha!=atlas.identity or
        graph.receiver_id!=receiver.identity or graph.origin!=atlas.origin or
        not isinstance(graph.policy,CompositionPolicy) or graph.tick<atlas.tick or
        len(graph.edges)>graph.policy.max_edges):
        raise ValueError("graph must pin exact atlas revision")
    available={e.entry_id:e for slot in atlas.slots for e in slot}
    keys=[e.entry_ids for e in graph.edges];p=graph.policy
    if keys!=sorted(set(keys)): raise ValueError("noncanonical or duplicate composition edges")
    for e in graph.edges:
        if (len(e.entry_ids)!=2 or len(set(e.entry_ids))!=2 or any(k not in available for k in e.entry_ids)
            or e.direction not in ("AB","BA") or e.prototype.origin!=graph.origin or
            not atlas.tick<e.prototype.tick<e.tick<=graph.tick or not 0.<e.radius<=p.max_radius
            or not math.isfinite(_cue_distance(e.continuation,e.continuation))
            or any(len(v)!=3 for v in (e.lower,e.upper,e.prediction))
            or any(not all(math.isfinite(q) for q in (lo,hi,mid)) or lo-p.prediction_slack<p.min_gain or
                   not lo<=mid<=hi or hi-lo>p.max_fit_width
                   for lo,hi,mid in zip(e.lower,e.upper,e.prediction))):
            raise ValueError("malformed qualified composition edge")
        x._validate_context(receiver,e.prototype)
        x._validate_context(receiver,e.second_prototype)
        if not _same_boundary(e.prototype,e.second_prototype): raise ValueError("unmatched edge prototypes")
        first,second=(available[k].prototype for k in e.entry_ids)
        if ((first.module,first.plane)>=(second.module,second.plane) or
            (first.module,first.plane)!=(e.prototype.module,e.prototype.plane)
            or (second.module,second.plane)!=(e.second_prototype.module,e.second_prototype.plane)
            or x._distance(receiver,first,e.prototype,atlas.policy)>available[e.entry_ids[0]].radius
            or x._distance(receiver,second,e.second_prototype,atlas.policy)>available[e.entry_ids[1]].radius):
            raise ValueError("composition edge address/coverage mismatch")
        for key,pair in zip(e.entry_ids,e.impulses):
            q=available[key].prototype
            if (np.linalg.norm(pair)<=h.EPS or np.linalg.norm(receiver.maps[q.module,q.plane]@pair)<=h.EPS):
                raise ValueError("invalid reference impulse")
        h._label(e.evidence_sha)
    if graph.edges and graph.tick!=max(e.tick for e in graph.edges):
        raise ValueError("composition graph chronology mismatch")


@dataclass(frozen=True)
class Qualification:
    status: str
    before_sha: str
    after_sha: str
    edge_id: str | None = None
    case_statuses: tuple[str,...] = ()


def qualify(receiver,atlas,graph,fit,held,protected,fresh,*,commit_chemistry):
    """Fit-only interval/medoid; held and fresh test prediction, never tune it.

    Edges are immutable within an atlas revision. Protected panels test the
    selected order's retention on separately observed contexts; no eviction.
    """
    _validate_graph(receiver,atlas,graph);p=graph.policy
    diagnostics=()
    def refuse(status): return graph,Qualification(status,graph.identity,graph.identity,case_statuses=diagnostics)
    fit,held,protected=tuple(fit),tuple(held),tuple(protected)
    if min(len(fit),len(held),len(protected))<p.min_trials: return refuse("insufficient_panels")
    if max(len(fit),len(held),len(protected))>p.max_trials_per_panel: return refuse("panel_budget")
    rows=fit+held+protected+(fresh,)
    if not all(isinstance(z,Case) for z in rows): raise ValueError("raw composition cases required")
    if any(z.plan.origin!=graph.origin for z in rows): return refuse("mixed_origin")
    keys={z.plan.entry_ids for z in rows}
    if len(keys)!=1: return refuse("different_entry_pair")
    if len({z.plan.vocabulary for z in rows})!=1: return refuse("vocabulary_changed")
    if len({z.plan.dwell for z in rows})!=1: return refuse("horizon_changed")
    key=next(iter(keys))
    if any(e.entry_ids==key for e in graph.edges): return refuse("edge_already_qualified")
    if len(graph.edges)>=p.max_edges: return refuse("edge_capacity")
    # Independent ordered anchor/source identities, disjoint trajectories.
    ticks=[z.plan.context.tick for z in rows]
    if (ticks!=sorted(set(ticks)) or ticks[0]<=graph.tick or
        len({z.plan.context.source_id for z in rows})!=len(rows) or
        len({z.plan.context.anchor_sha for z in rows})!=len(rows)):
        return refuse("nonindependent_or_stale")
    evidence=[assess(receiver,atlas,z.plan,z.observation,targets=z.targets,policy=p) for z in rows]
    diagnostics=tuple(e.status for e in evidence)
    if any(e.end_tick is None for e in evidence): return refuse("incomplete_matched_evidence")
    if any(e.end_tick>=tick for e,tick in zip(evidence,ticks[1:])):
        return refuse("overlapping_trajectories")
    if not isinstance(commit_chemistry,a.ResonanceChemistry): raise ValueError("commit chemistry required")
    commit_tick=commit_chemistry.tick
    t._chemistry(receiver,commit_chemistry,commit_tick)
    if (not commit_chemistry.awake or commit_chemistry.f_mod<=0. or
        any(commit_chemistry.availability[q.action.module]<atlas.threshold_policy.min_availability
            for q in fresh.plan.queries)):
        return refuse("consolidation_chemistry_closed")
    if commit_tick<=evidence[-1].end_tick: return refuse("unconfirmed_chronology")
    nf,nh=len(fit),len(held);learn=evidence[:nf]+evidence[nf:nf+nh]+[evidence[-1]]
    if any(e.status!="ordered_synergy" for e in learn): return refuse("nonpositive_learning_panel")
    direction=learn[0].direction
    if any(e.direction!=direction for e in learn): return refuse("order_conflict")
    m=np.asarray([e.metrics for e in evidence[:nf]])
    lo,hi,mid=m.min(0),m.max(0),m.mean(0)
    if np.any(hi-lo>p.max_fit_width): return refuse("unstable_fit_prediction")
    if np.any(lo-p.prediction_slack<p.min_gain): return refuse("insufficient_predictive_margin")
    for ev in evidence[nf:nf+nh]+[evidence[-1]]:
        if np.any(np.asarray(ev.metrics)<lo-p.prediction_slack) or np.any(np.asarray(ev.metrics)>hi+p.prediction_slack):
            return refuse("prediction_miss")
    dist=lambda u,v:_plan_distance(receiver,atlas,u.plan,v.plan.context,v.plan.continuation,
                                         tuple(q.harmonic_delta for q in v.plan.actions))
    extent,_,prototype=min((max(dist(z,q) for q in fit),z.plan.identity,z) for z in fit)
    radius=extent+p.radius_slack
    if not math.isfinite(radius) or radius>p.max_radius: return refuse("scattered_fit_context")
    if any(dist(prototype,z)>radius for z in held+(fresh,)):
        return refuse("prediction_context_outside_radius")
    for z,ev in zip(protected,evidence[nf+nh:-1]):
        # A protected case may not exhibit synergy, but the selected order
        # must retain all three labels. assess's retention result applies to
        # the winning direction; require protected same direction.
        if (ev.direction!=direction or ev.status not in ("ordered_synergy","no_compositional_advantage") or
            dist(prototype,z)>radius):
            return refuse("protected_retention_or_coverage")
    edge=Edge(key,direction,prototype.plan.context,prototype.plan.queries[1].context,
              prototype.plan.continuation,prototype.plan.vocabulary,prototype.plan.dwell,
              tuple(q.harmonic_delta for q in prototype.plan.actions),radius,
              tuple(map(float,lo)),tuple(map(float,hi)),tuple(map(float,mid)),commit_tick,
              h._digest(graph.identity,[(z.plan.identity,z.observation.identity,z.targets) for z in rows],
                        asdict(commit_chemistry)))
    result=replace(graph,tick=commit_tick,edges=tuple(sorted(graph.edges+(edge,),key=lambda e:e.entry_ids)))
    _validate_graph(receiver,atlas,result)
    return result,Qualification("qualified",graph.identity,result.identity,edge.identity,diagnostics)


@dataclass(frozen=True)
class Prediction:
    plan: Plan
    edge_id: str
    direction: str
    empirical_lower: float
    predicted_gain: float
    distance: float


def predict(receiver,atlas,graph,queries,continuation,*,vocabulary,dwell=1):
    """Autonomous target-free ranking of previously held/fresh-tested edges.

    Fit minimum is an empirical lower bound, not a confidence guarantee;
    rank conservatively by the worst admitted observed value minus slack.
    """
    _validate_graph(receiver,atlas,graph);p=graph.policy
    enum=propose(receiver,atlas,queries,continuation,vocabulary=vocabulary,dwell=dwell,origin=graph.origin,policy=p)
    edges={e.entry_ids:e for e in graph.edges};out=[];refused=list(enum.refusals)
    for plan in enum.plans:
        e=edges.get(plan.entry_ids)
        if e is None: refused.append((plan.identity,"unqualified_pair"));continue
        if plan.context.tick<=graph.tick or plan.context.tick-e.tick>p.max_age_ticks:
            refused.append((plan.identity,"stale_or_expired_prediction"));continue
        if plan.dwell!=e.dwell:
            refused.append((plan.identity,"horizon_changed"));continue
        if plan.vocabulary!=e.vocabulary:
            refused.append((plan.identity,"vocabulary_changed"));continue
        d=_plan_distance(receiver,atlas,plan,e.prototype,e.continuation,e.impulses)
        if d>e.radius: refused.append((plan.identity,"outside_prediction_context"));continue
        out.append(Prediction(plan,e.identity,e.direction,max(0.,e.lower[0]-p.prediction_slack),
                              e.prediction[0],d))
    return tuple(sorted(out,key=lambda q:(-q.empirical_lower,q.plan.cost,q.edge_id))),tuple(refused)


def export_graph(receiver,atlas,graph):
    _validate_graph(receiver,atlas,graph)
    body=dict(schema=SCHEMA,atlas_sha=graph.atlas_sha,receiver_id=graph.receiver_id,
        origin=graph.origin,tick=graph.tick,policy=t._json_data(graph.policy),
        edges=[t._json_data(e) for e in graph.edges])
    return dict(body,sha256=h._digest(body))


def restore_graph(receiver,atlas,payload,*,origin="native"):
    if not isinstance(payload,dict) or set(payload)!={"schema","atlas_sha","receiver_id","origin","tick","policy","edges","sha256"}:
        raise ValueError("invalid graph snapshot")
    body={k:v for k,v in payload.items() if k!="sha256"}
    if (payload["schema"]!=SCHEMA or payload["origin"]!=origin or payload["sha256"]!=h._digest(body)):
        raise ValueError("graph snapshot integrity/origin mismatch")
    edges=[]
    for row in payload["edges"]:
        raw=dict(row)
        for k in ("prototype","second_prototype"):
            c=dict(raw[k])
            c["chemistry"]=a.ResonanceChemistry(**c["chemistry"])
            c["previous_frame"]=h.EventFrame(**c["previous_frame"])
            raw[k]=x.Context(**c)
        for k in ("entry_ids","lower","upper","prediction"): raw[k]=tuple(raw[k])
        edges.append(Edge(**raw))
    graph=Graph(payload["atlas_sha"],payload["receiver_id"],payload["origin"],payload["tick"],
                CompositionPolicy(**payload["policy"]),tuple(edges))
    _validate_graph(receiver,atlas,graph)
    return graph
