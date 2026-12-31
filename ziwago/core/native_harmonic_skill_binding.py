"""HMT-9: independent local skill acquisition and free sequence binding.

A skill is a *born* HMT5 context, qualified from raw HMT4 panels, never
a token lookup. The bank does not train a joint pair. First and second
composition phases retrieve by the observed block-local harmonic chart.
The second reads fresh Mesh feedback, or deliberately stale/frozen chart
in matched controls. Every continuation comes from the previous full
vocabulary winner; EOS and a fixed safety cap are the only stops.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import numpy as np
from . import adaptive_harmonic_planning as g

a,h,x,c,t=g.a,g.h,g.x,g.c,g.t
ARMS=("base","sham","nearest","first_only","frozen","stale","adaptive","feedback_only")
SCHEMA="hmt9-independent-skills-v1"


@dataclass(frozen=True)
class Policy:
    planning: g.Policy=g.Policy()
    max_skills: int=16
    max_steps: int=6
    max_work_ticks: int=48
    max_atomic_cases: int=25

    def __post_init__(self):
        if not isinstance(self.planning,g.Policy):raise ValueError("HMT7 planning policy required")
        for key,lo,hi in (("max_skills",2,64),("max_steps",2,32),
                         ("max_work_ticks",1,256),("max_atomic_cases",7,97)):
            v=a._int(getattr(self,key),key,lo)
            if v>hi:raise ValueError("skill policy limit: "+key)
            object.__setattr__(self,key,v)


def work_budget(policy):
    required=len(ARMS)*policy.max_steps
    if required>policy.max_work_ticks:raise ValueError("sequence worst-case work budget exceeded")
    return required


@dataclass(frozen=True)
class Skill:
    phase: int
    factor: str
    entry_id: str
    entry_sha: str
    forms: tuple[str,...]
    anchors: tuple[str,...]
    source_ids: tuple[str,...]
    learned_tick: int
    vocabulary: tuple[int,...]

    @property
    def identity(self):return h._digest(asdict(self))


@dataclass(frozen=True)
class Bank:
    atlas: x.Atlas
    policy: Policy
    skills: tuple[Skill,...]=()

    @property
    def identity(self):return h._digest(SCHEMA,self.atlas.identity,asdict(self.policy),
                                         [q.identity for q in self.skills])


def initial_bank(receiver,*,tick,origin="native",policy=Policy(),atlas_policy=x.AtlasPolicy(),
                 threshold_policy=t.ThresholdPolicy()):
    return Bank(x.initial_atlas(receiver,tick=tick,origin=origin,policy=atlas_policy,
                               threshold_policy=threshold_policy),policy)


def _entry_sha(e):return h._digest(e.entry_id,e.prototype.identity,e.radius,e.plasticity.identity,e.evidence_sha)


def validate_bank(receiver,bank):
    if not isinstance(bank,Bank) or not isinstance(bank.policy,Policy):
        raise ValueError("explicit skill bank required")
    x._validate_atlas(receiver,bank.atlas)
    available=g._available(bank.atlas)
    if len(bank.skills)>bank.policy.max_skills or len(bank.skills)!=len(available):
        raise ValueError("skill capacity or unbound atlas entry")
    keys=[(s.phase,s.factor) for s in bank.skills]
    if keys!=sorted(set(keys)) or len({s.entry_id for s in bank.skills})!=len(keys):
        raise ValueError("duplicate or noncanonical atomic skills")
    anchors=set();sources=set();addresses=set();forms=set()
    for s in bank.skills:
        if s.phase not in (0,1) or type(s.phase) is not int:raise ValueError("atomic phase required")
        h._label(s.factor);e=available.get(s.entry_id)
        if c._vocab(s.vocabulary)!=s.vocabulary or (bank.skills and s.vocabulary!=bank.skills[0].vocabulary):
            raise ValueError("atomic skills must share the exact registered vocabulary")
        if e is None or s.entry_sha!=_entry_sha(e) or s.learned_tick!=e.plasticity.tick:
            raise ValueError("skill provenance detached from HMT5")
        address=(e.prototype.module,e.prototype.plane)
        if address in addresses:raise ValueError("skills require distinct physical planes")
        addresses.add(address)
        if not (len(s.forms)==len(s.anchors)==len(s.source_ids) and 7<=len(s.forms)<=bank.policy.max_atomic_cases):
            raise ValueError("incomplete acquisition ledger")
        for seq,seen in ((s.forms,forms),(s.anchors,anchors),(s.source_ids,sources)):
            if len(set(seq))!=len(seq) or seen.intersection(seq):
                raise ValueError("shared independent acquisition evidence")
            for v in seq:h._label(v)
            seen.update(seq)


@dataclass(frozen=True)
class Acquisition:
    status: str
    before_sha: str
    after_sha: str
    skill_id: str | None=None
    atlas_status: str | None=None
    plasticity_status: str | None=None


def acquire(receiver,bank,phase,factor,fit,held,protected,fresh,*,commit_chemistry):
    """Acquire one atomic skill from separately collected physical/synthetic panels.

    The factor/form labels are experiment provenance only; no target or factor
    label enters retrieval. Different atoms cannot share planes, forms or raw
    anchors. Failed acquisition is functional and never partially installed.
    """
    validate_bank(receiver,bank)
    phase=a._int(phase,"atomic phase");h._label(factor)
    if phase not in (0,1):raise ValueError("two explicit atomic phases")
    def refuse(status,receipt=None):
        return bank,Acquisition(status,bank.identity,bank.identity,
            atlas_status=None if receipt is None else receipt.status,
            plasticity_status=None if receipt is None else receipt.plasticity_status)
    if len(bank.skills)>=bank.policy.max_skills:return refuse("skill_capacity")
    if any((s.phase,s.factor)==(phase,factor) for s in bank.skills):return refuse("atom_already_acquired")
    fit,held,protected=map(tuple,(fit,held,protected));rows=fit+held+protected+(fresh,)
    if len(rows)>bank.policy.max_atomic_cases:return refuse("atomic_panel_budget")
    if min(map(len,(fit,held,protected)))<bank.atlas.threshold_policy.min_trials:return refuse("insufficient_panels")
    if any(not isinstance(z,AtomicCase) for z in rows):raise ValueError("raw atomic context cases required")
    vocab=rows[0].boundary.vocabulary
    if any(z.boundary.vocabulary!=vocab for z in rows) or (bank.skills and bank.skills[0].vocabulary!=vocab):
        return refuse("vocabulary_conflict")
    for z in rows: _verify_atomic(receiver,bank,z)
    forms=tuple(z.boundary.form for z in rows)
    anchors=tuple(z.context.anchor_sha for z in rows);sources=tuple(z.context.source_id for z in rows)
    ticks=[z.context.tick for z in rows]
    if (len(forms)!=len(rows) or len(set(forms))!=len(rows) or len(set(anchors))!=len(rows)
        or len(set(sources))!=len(rows) or ticks!=sorted(set(ticks)) or ticks[0]<=bank.atlas.tick):
        return refuse("nonindependent_atomic_panels")
    # No overlapping physical windows, even when a caller changes a label.
    ends=[max((q.probe.base.frames[-1].tick for q in z.learning.sweep.samples),default=z.context.tick) for z in rows]
    if any(u>=v for u,v in zip(ends,ticks[1:])) or commit_chemistry.tick<=ends[-1]:
        return refuse("overlapping_atomic_windows")
    if any(set(forms)&set(s.forms) or set(anchors)&set(s.anchors) or set(sources)&set(s.source_ids)
           for s in bank.skills):return refuse("reused_atomic_evidence")
    address=(fresh.context.module,fresh.context.plane)
    if bank.atlas.slots[address[0]*h.P+address[1]]:return refuse("shared_physical_plane")
    nxt,receipt=x.consolidate_atlas(receiver,bank.atlas,[z.case for z in fit],[z.case for z in held],
                                    [z.case for z in protected],fresh.case,commit_chemistry)
    if nxt is bank.atlas or receipt.status!="born":return refuse("atomic_evidence_refused",receipt)
    e=g._available(nxt)[receipt.entry_id]
    skill=Skill(phase,factor,e.entry_id,_entry_sha(e),forms,anchors,sources,commit_chemistry.tick,vocab)
    result=Bank(nxt,bank.policy,tuple(sorted(bank.skills+(skill,),key=lambda s:(s.phase,s.factor))))
    validate_bank(receiver,result)
    return result,Acquisition("acquired",bank.identity,result.identity,skill.identity,receipt.status,receipt.plasticity_status)


@dataclass(frozen=True)
class TokenCue:
    token: int
    cue: np.ndarray
    bins: np.ndarray

    def __post_init__(self):
        object.__setattr__(self,"token",a._int(self.token,"registered token"))
        object.__setattr__(self,"cue",h._array(self.cue,(h.DIM,)))
        object.__setattr__(self,"bins",g._bins(self.bins))
        if np.linalg.norm(self.cue)<=h.EPS:raise ValueError("nonzero canonical cue required")

    @property
    def identity(self):return h._digest(self.token,self.cue,self.bins)


@dataclass(frozen=True)
class Boundary:
    before: a.ResonanceState
    pre: a.ResonanceChemistry
    post: a.ResonanceChemistry
    frame: h.EventFrame
    anchor: str
    previous: TokenCue
    initial: TokenCue
    role: a.RoleTransportTicket
    modules: tuple[int,...]
    vocabulary: tuple[int,...]
    eos: int

    def __post_init__(self):
        object.__setattr__(self,"modules",g._modules(self.modules))
        object.__setattr__(self,"vocabulary",c._vocab(self.vocabulary))
        object.__setattr__(self,"eos",a._int(self.eos,"EOS"))
        if self.eos not in self.vocabulary or self.previous.token not in self.vocabulary or self.initial.token not in self.vocabulary:
            raise ValueError("registered full vocabulary, initial/previous token and EOS required")
        if self.initial.token==self.eos:raise ValueError("initial input cannot be EOS")
        h._label(self.anchor)

    @property
    def identity(self):
        return h._digest(g._state_sha(self.before),asdict(self.pre),asdict(self.post),self.frame.identity,
            self.anchor,self.previous.identity,self.initial.identity,g._role_sha(self.role),
            self.modules,self.vocabulary,self.eos)

    @property
    def form(self):
        # Only the actually bound two-token sensory form, not a semantic label.
        return h._digest(self.previous.token,self.initial.token)


def boundary_state(receiver,boundary):
    b=boundary
    if not isinstance(b,Boundary):raise ValueError("actual observed source boundary required")
    return g.evolve(receiver,b.before,b.pre,b.post,b.frame,b.anchor,b.previous.token,
                    b.previous.bins,b.role,b.modules)


@dataclass(frozen=True)
class AtomicCase:
    boundary: Boundary
    case: x.ContextCase

    @property
    def context(self):return self.case.context

    @property
    def learning(self):return self.case.learning


def _verify_atomic(receiver,bank,z):
    if not isinstance(z.case,x.ContextCase):raise ValueError("raw atomic case required")
    b=z.boundary;state,receipt=boundary_state(receiver,b)
    q=z.learning.sweep.action
    ctx=x.capture_context(receiver,b.before,state,receipt,q,b.post,b.frame,b.initial.cue,
                          anchor_sha=b.anchor,origin=bank.atlas.origin)
    if ctx.identity!=z.context.identity or any(p.probe.base.vocabulary!=b.vocabulary
                                               for p in z.learning.sweep.samples):
        raise ValueError("atomic evidence must bind actual chart, sensory form and vocabulary")


def _initial_reads(receiver,bank,b,row,*,phase=None,spent=0.,exclude=None):
    """HMT5 read of the observed pre-action chart, possibly with stale cue query."""
    state,receipt=boundary_state(receiver,b)
    p=bank.policy.planning;atlas=bank.atlas
    actions=h.transport_actions(receiver,b.before,state,receipt,max_native_norm=p.max_native_norm)
    occupied=[q for q in actions if atlas.slots[q.module*h.P+q.plane]]
    if len(occupied)>p.max_inputs:return (), (("candidates","candidate_budget"),)
    selected=[];refused=[] if actions else [("transport","no_observed_transport")]
    skills={s.entry_id:s for s in bank.skills}
    for q in occupied:
        if (q.module,q.plane)==exclude:continue
        ctx=x.capture_context(receiver,b.before,state,receipt,q,b.post,b.frame,row.cue,anchor_sha=b.anchor,
                              origin=atlas.origin)
        rd=x.retrieve(receiver,atlas,ctx,q,origin=atlas.origin)
        if rd.action is None:refused.append((q.identity,rd.status));continue
        s=skills[rd.entry_id]
        if phase is not None and s.phase!=phase:continue
        cost=float(np.linalg.norm(rd.action.native_delta)/np.linalg.norm(row.cue))
        if spent+cost>p.max_total_relative_norm:refused.append((q.identity,"remaining_norm_budget"));continue
        e=g._available(atlas)[rd.entry_id];ev=e.plasticity.slots[q.module*h.P+q.plane]
        selected.append(g.Candidate(ctx,q,rd.entry_id,rd.gain,rd.action,ev.min_observed_gain,cost))
    return tuple(selected),tuple(refused)


@dataclass(frozen=True)
class Choice:
    status: str
    candidate: g.Candidate | None=None
    support_sha: str | None=None
    refusals: tuple[tuple[str,str],...]=()

    @property
    def identity(self):
        return h._digest(self.status,None if self.candidate is None else self.candidate.identity,
                        self.support_sha,self.refusals)

    @property
    def action(self):return None if self.candidate is None else self.candidate.action


def _pick(bank,candidates,refusals,*,phase,support=None):
    by_id={s.entry_id:s for s in bank.skills}
    eligible=[q for q in candidates if phase is None or by_id[q.entry_id].phase==phase]
    if not eligible:return Choice("abstain_no_covered_skill",support_sha=support,refusals=refusals)
    q=min(eligible,key=lambda v:(-v.strength,v.cost,v.entry_id))
    return Choice("selected_skill",q,support,refusals)


def _initial_choice(receiver,bank,b,row,*,phase=None,nearest=False,spent=0.,exclude=None):
    qs,refusals=_initial_reads(receiver,bank,b,row,phase=phase,spent=spent,exclude=exclude)
    if nearest and qs:
        entries=g._available(bank.atlas)
        q=min(qs,key=lambda v:(x._distance(receiver,v.context,entries[v.entry_id].prototype,bank.atlas.policy),
                              v.cost,v.entry_id))
        return Choice("nearest_skill",q,b.identity,refusals)
    return _pick(bank,qs,refusals,phase=phase,support=b.identity)


def _replay(receiver,bank,choice,row,post,spent):
    """Stale/frozen operator retains its old source ID/clock; recheck current dose."""
    if choice.candidate is None:return choice
    q=choice.candidate
    cost=float(np.linalg.norm(q.action.native_delta)/np.linalg.norm(row.cue))
    if (spent+cost>bank.policy.planning.max_total_relative_norm or
        not c._dose_allowed(receiver,q.original,q.gain,post,row.cue,bank.atlas.threshold_policy)):
        return Choice("abstain_replay_chemistry_or_norm",support_sha=choice.support_sha,
                      refusals=choice.refusals+((q.identity,"current_budget"),))
    return Choice("selected_replay",replace(q,cost=cost),choice.support_sha,choice.refusals)


@dataclass(frozen=True)
class Step:
    source: TokenCue
    choice_sha: str
    status: str
    entry_id: str | None
    dose_id: str | None
    relative_norm: float
    window: h.Arm
    pre: a.ResonanceChemistry
    post: a.ResonanceChemistry
    winner: int

    @property
    def identity(self):
        return h._digest(self.source.identity,self.choice_sha,self.status,self.entry_id,self.dose_id,
                         self.relative_norm,self.window.identity,asdict(self.pre),asdict(self.post),self.winner)


@dataclass(frozen=True)
class Trace:
    steps: tuple[Step,...]
    stop: str

    @property
    def identity(self):return h._digest([s.identity for s in self.steps],self.stop)

    @property
    def tokens(self):return tuple(q.winner for q in self.steps)


@dataclass(frozen=True)
class Observation:
    origin: str
    bank_sha: str
    boundary_sha: str
    traces: tuple[Trace,...]

    @property
    def identity(self):return h._digest(self.origin,self.bank_sha,self.boundary_sha,[q.identity for q in self.traces])


def _choose(receiver,bank,b,arm,index,row,history):
    """Same target-free selector for native collection and independent replay."""
    if arm not in ARMS or index!=len(history):raise ValueError("invalid sequence policy clock")
    if bank.skills and b.vocabulary!=bank.skills[0].vocabulary:
        raise ValueError("registered vocabulary changed since acquisition")
    if index>=2 or arm in ("base","sham") or (index==0 and arm=="feedback_only"):
        return Choice("untreated")
    if index==0:
        return _initial_choice(receiver,bank,b,row,phase=None if arm=="nearest" else 0,nearest=arm=="nearest")
    if arm in ("first_only","nearest"):return Choice("untreated")
    first=history[0]
    # The branch uses exactly its own generated first token; no teacher input.
    if row.token!=first.winner or first.winner==b.eos:raise ValueError("free sequence feedback mismatch")
    initial=_initial_choice(receiver,bank,b,b.initial,phase=0) if arm!="feedback_only" else Choice("untreated")
    spent=first.relative_norm
    exclude=None if initial.action is None else (initial.action.module,initial.action.plane)
    if arm in ("frozen","stale"):
        old=_initial_choice(receiver,bank,b,b.initial if arm=="frozen" else row,phase=1,
                            spent=spent,exclude=exclude)
        return _replay(receiver,bank,old,row,first.post,spent)
    state,_=boundary_state(receiver,b)
    fresh=g.discover(receiver,bank.atlas,state,first.pre,first.post,first.window.frames[0],
              first.window.end_sha,row.cue,first.source.token,first.source.bins,b.role,b.modules,
              origin=bank.atlas.origin,exclude=exclude,spent=spent,policy=bank.policy.planning)
    return _pick(bank,fresh.candidates,fresh.refusals,phase=1,support=fresh.identity)


def fp32_realizable(cue,delta):
    """Match HMT3's strict two-sided representability, without changing its cap."""
    base=np.asarray(cue,dtype=np.float32)
    desired=np.asarray(delta,dtype=np.float64)
    shift=desired.astype(np.float32)
    tol=max(h.EPS,1e-4*float(np.linalg.norm(desired)))
    if not np.array_equal(base.astype(np.float64),cue):return False
    return all(np.linalg.norm((base+sign*shift).astype(np.float64)-base.astype(np.float64)
                              -sign*desired)<=tol for sign in (1,-1))


def choose(receiver,bank,b,arm,index,row,history):
    rd=_choose(receiver,bank,b,arm,index,row,history)
    # Native readback must satisfy representability on the *current* cue.
    # This gate is independently replayable; actual torch realization remains
    # a second hard guard. Synthetic controls retain their declared precision.
    if bank.atlas.origin=="native" and rd.action is not None and not fp32_realizable(row.cue,rd.action.native_delta):
        return Choice("abstain_device_precision",support_sha=rd.support_sha,
                      refusals=rd.refusals+((rd.candidate.identity,"fp32_unrepresentable"),))
    return rd

def capture_step(row,choice,window,pre,post):
    q=choice.candidate
    winner=window.vocabulary[int(np.argmax(window.scores))]
    return Step(row,choice.identity,choice.status,None if q is None else q.entry_id,
                None if q is None else q.action.identity,0. if q is None else q.cost,
                window,pre,post,winner)


@dataclass(frozen=True)
class Evidence:
    status: str
    tokens: tuple[tuple[int,...],...]=()
    exact: tuple[bool,...]=()
    token_correct: tuple[int,...]=()
    stops: tuple[str,...]=()
    selected_skills: tuple[str,...]=()
    actual_work: int=0


def assess(receiver,bank,b,observation,*,target):
    """Reproduce every choice and physical/autoregressive receipt before labels."""
    validate_bank(receiver,bank);work_budget(bank.policy);boundary_state(receiver,b)
    if (not isinstance(observation,Observation) or observation.origin!=bank.atlas.origin
        or observation.bank_sha!=bank.identity or observation.boundary_sha!=b.identity):
        raise ValueError("observation not bound to exact bank and source")
    if len(observation.traces)!=len(ARMS):return Evidence("incomplete_controls")
    target=tuple(a._int(v,"post observation target") for v in target)
    if not target or target[-1]!=b.eos or b.eos in target[:-1] or any(v not in b.vocabulary for v in target):
        raise ValueError("target must contain natural terminal EOS and registered tokens")
    by_token={b.initial.token:b.initial.identity,b.previous.token:b.previous.identity}
    if b.initial.token==b.previous.token and b.initial.identity!=b.previous.identity:
        raise ValueError("inconsistent canonical token rows")
    work=0
    for arm,trace in zip(ARMS,observation.traces):
        if not 1<=len(trace.steps)<=bank.policy.max_steps:return Evidence("invalid_sequence_length")
        prev=None
        for k,step in enumerate(trace.steps):
            pre=step.pre;post=step.post;w=step.window
            t._chemistry(receiver,pre,b.post.tick+k);t._chemistry(receiver,post,b.post.tick+k+1)
            if (w.vocabulary!=b.vocabulary or w.restored_sha!=b.anchor or len(w.frames)!=1
                or w.frames[0].tick!=post.tick or post.time_ms<=pre.time_ms or
                (k==0 and (step.source.identity!=b.initial.identity or pre!=b.post)) or
                (k and (step.source.token!=prev.winner or prev.winner==b.eos or pre!=prev.post
                        or w.start_sha!=prev.window.end_sha))):
                return Evidence("unmatched_autoregressive_chain")
            if step.source.token not in b.vocabulary:return Evidence("unregistered_source")
            old=by_token.setdefault(step.source.token,step.source.identity)
            if old!=step.source.identity:return Evidence("inconsistent_token_cue")
            rd=choose(receiver,bank,b,arm,k,step.source,trace.steps[:k])
            expected=capture_step(step.source,rd,w,pre,post)
            if expected.identity!=step.identity:return Evidence("choice_or_winner_mismatch")
            cue=step.source.cue;dose=rd.action
            if dose is None:
                if not np.array_equal(w.cue,cue):return Evidence("unexpected_impulse")
            elif np.linalg.norm(w.cue-cue-dose.native_delta)>max(h.EPS,1e-4*np.linalg.norm(dose.native_delta)):
                return Evidence("unmatched_impulse")
            if not pre.awake or not post.awake or w.frames[0].phase!="awake":
                return Evidence("chemistry_or_phase_closed")
            prev=step;work+=1
        natural=prev.winner==b.eos
        if trace.stop!=("eos" if natural else "cap") or (not natural and len(trace.steps)!=bank.policy.max_steps):
            return Evidence("non_native_stop")
    # Identical actual input histories must reproduce the same physical
    # state, even when distinct policies independently choose that input.
    tr=observation.traces
    if tr[0].identity!=tr[1].identity:return Evidence("sham_mismatch")
    for i,trace in enumerate(tr):
        for other in tr[:i]:
            for u,v in zip(trace.steps,other.steps):
                if u.window.start_sha!=v.window.start_sha or u.pre!=v.pre:return Evidence("prefix_mismatch")
                if not np.array_equal(u.window.cue,v.window.cue):break
                if u.window.identity!=v.window.identity or u.post!=v.post:return Evidence("prefix_mismatch")
    tokens=tuple(z.tokens for z in tr);exact=tuple(z==target for z in tokens)
    correct=tuple(sum(u==v for u,v in zip(z,target)) for z in tokens)
    stops=tuple(z.stop for z in tr);adaptive=tr[6]
    selected=tuple(q.entry_id for q in adaptive.steps if q.entry_id is not None)
    def out(status):return Evidence(status,tokens,exact,correct,stops,selected,work)
    if len(selected)!=2:return out("adaptive_abstention_or_early_eos")
    for step in adaptive.steps:
        if not np.any(step.window.frames[0].final_source>=0):return out("eventless_adaptive_window")
        if step.entry_id is not None:
            e=g._available(bank.atlas)[step.entry_id]
            if step.window.frames[0].status(receiver.zones[e.prototype.module])!="delivered":
                return out("local_delivery_missing")
    # Compare local event boundaries only where the unperturbed input and
    # pre-state are matched. Once the winners diverge, later physical
    # histories differ naturally; do not enforce a fictitious paired frame.
    entries=g._available(bank.atlas)
    def zone_set(u,v):
        return {receiver.zones[entries[z.entry_id].prototype.module] for z in (u,v) if z.entry_id is not None}
    for control in tr:
        u,v=adaptive.steps[0],control.steps[0]
        if not g._local_boundary(u.window.frames[0],v.window.frames[0],zone_set(u,v)):
            return out("nonlocal_matched_event_boundary")
        if (len(adaptive.steps)>1 and len(control.steps)>1 and u.window.identity==v.window.identity):
            u,v=adaptive.steps[1],control.steps[1]
            if not g._local_boundary(u.window.frames[0],v.window.frames[0],zone_set(u,v)):
                return out("nonlocal_matched_event_boundary")
    # Exact content and naturally emitted EOS, and strictly more correct
    # positions than *every* comparator, not just a favorable single arm.
    if not exact[6]:return out("sequence_not_acquired")
    if any(exact[j] or correct[j]>=correct[6] for j in range(len(ARMS)) if j!=6):
        return out("no_counterfactual_sequence_advantage")
    return out("counterfactual_sequence_acquired")


@dataclass(frozen=True)
class SequenceCase:
    boundary: Boundary
    observation: Observation
    factors: tuple[str,str]  # held-out labels, never passed to choose/collect
    target: tuple[int,...]


@dataclass(frozen=True)
class Panel:
    status: str
    held: tuple[Evidence,...]
    protected: tuple[Evidence,...]
    fresh: tuple[Evidence,...]


def evaluate_panel(receiver,bank,held,protected,fresh):
    """Whole unseen joint classes, new observed forms, no joint fit or update.

    Every result remains visible, including early EOS, caps and refusals.
    Labels are supplied by the experimental dataset, not inferred semantics.
    """
    validate_bank(receiver,bank)
    held,protected,fresh=map(tuple,(held,protected,fresh));rows=held+protected+fresh
    def refuse(s):return Panel(s,(),(),())
    p=bank.policy.planning
    if min(map(len,(held,protected,fresh)))<p.min_trials or max(map(len,(held,protected,fresh)))>p.max_trials_per_panel:
        return refuse("sequence_panel_budget")
    if any(not isinstance(z,SequenceCase) for z in rows):raise ValueError("raw labeled sequence cases required")
    learned={(s.phase,s.factor):s.entry_id for s in bank.skills}
    if any(len(z.factors)!=2 or (0,z.factors[0]) not in learned or (1,z.factors[1]) not in learned for z in rows):
        return refuse("unknown_independent_factor")
    # No joint-label tuning: fresh must be a different entire class from held.
    if {z.factors for z in held+protected}&{z.factors for z in fresh}:return refuse("joint_class_leakage")
    forms=[z.boundary.form for z in rows];anchors=[z.boundary.anchor for z in rows]
    ticks=[z.boundary.post.tick for z in rows]
    acquisition_forms={v for s in bank.skills for v in s.forms}
    if (len(set(forms))!=len(forms) or set(forms)&acquisition_forms or len(set(anchors))!=len(anchors)
        or ticks!=sorted(set(ticks)) or ticks[0]<=bank.atlas.tick
        or any(u+bank.policy.max_steps>=v for u,v in zip(ticks,ticks[1:]))):
        return refuse("reused_form_or_source_boundary")
    def evaluate(group):return tuple(assess(receiver,bank,z.boundary,z.observation,target=z.target) for z in group)
    he,pr,fr=evaluate(held),evaluate(protected),evaluate(fresh)
    status="qualified_unseen_sequence_binding"
    if any(e.status!="counterfactual_sequence_acquired" or
           e.selected_skills!=(learned[(0,z.factors[0])],learned[(1,z.factors[1])])
           for z,e in zip(held+fresh,he+fr)):
        status="unseen_sequence_gate_failed"
    # Retention is only meaningful on actually correct base responses.
    if any(not e.exact or not e.exact[0] or not e.exact[6] for e in pr):
        status="protected_sequence_gate_failed"
    return Panel(status,he,pr,fr)


def export_bank(receiver,bank):
    validate_bank(receiver,bank)
    body=dict(schema=SCHEMA,atlas=x.export_atlas(receiver,bank.atlas),
              policy=t._json_data(bank.policy),skills=[t._json_data(s) for s in bank.skills])
    return dict(body,sha256=h._digest(body))


def restore_bank(receiver,payload,*,origin="native"):
    if not isinstance(payload,dict) or set(payload)!={"schema","atlas","policy","skills","sha256"}:
        raise ValueError("invalid skill bank envelope")
    body={k:v for k,v in payload.items() if k!="sha256"}
    if payload["schema"]!=SCHEMA or payload["sha256"]!=h._digest(body):
        raise ValueError("skill bank checksum")
    atlas=x.restore_atlas(receiver,payload["atlas"],origin=origin)
    pp=dict(payload["policy"]);pp["planning"]=g.Policy(**pp["planning"]);policy=Policy(**pp)
    if len(payload["skills"])>policy.max_skills:raise ValueError("skill bank capacity")
    skills=[]
    for item in payload["skills"]:
        row=dict(item)
        for k in ("forms","anchors","source_ids","vocabulary"):row[k]=tuple(row[k])
        skills.append(Skill(**row))
    bank=Bank(atlas,policy,tuple(skills));validate_bank(receiver,bank)
    return bank
