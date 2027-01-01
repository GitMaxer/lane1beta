"""HMT10: precision-aware exploration of *executed*, not synthesized, transport.

All 32 addresses are audited. Amplitude grids are chosen before physical
scores, using the current FP32 cue, genuine HMT2 rotation, HMT4 chemistry
and norm bounds. No direction/dose amplification, tolerance relaxation or
decoder manipulation. Discovery is not acquisition: the lock freezes a
complete HMT4 schedule and an observed candidate objective for later panels.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import numpy as np
from . import native_harmonic_skill_binding as s

a,h,t,x=s.a,s.h,s.t,s.x
# Fixed, bounded dyadic lattice, declared before any native observations.
GRID=tuple(i/32 for i in range(1,33))
TRIPLES=tuple((GRID[i],GRID[i+j],GRID[i+2*j])
              for j in range(1,16) for i in range(32-2*j))
EPS=h.EPS


@dataclass(frozen=True)
class Policy:
    max_probe_ticks: int=24

    def __post_init__(self):
        n=a._int(self.max_probe_ticks,"physical exploration ticks",12)
        if n>32:raise ValueError("bounded one-window exploration")
        object.__setattr__(self,"max_probe_ticks",n)


def roundoff(cue,delta):
    """Two-sided observed FP32-algebra residual / original HMT3 tolerance.

    <=1 on BOTH signs; zero or nonfinite realized effects are never admitted.
    This conservative CPU preview never replaces the device preflight.
    """
    base=h._array(cue,(h.DIM,))
    delta=h._array(delta,(h.DIM,))
    norm=float(np.linalg.norm(delta))
    if not np.isfinite(norm) or norm<=EPS:raise ValueError("nonzero finite local differential required")
    with np.errstate(over="ignore",invalid="ignore"):
        fp=base.astype(np.float32)
        d=delta.astype(np.float32)
        if not np.isfinite(fp).all() or not np.array_equal(fp.astype(np.float64),base):
            raise ValueError("exact canonical FP32 cue required")
        p=(fp+d).astype(np.float64)-base
        m=(fp-d).astype(np.float64)-base
    tol=max(EPS,1e-4*norm)
    if not np.isfinite(p).all() or not np.isfinite(m).all():return None
    if not np.any(p) or not np.any(m):return None
    return (float(np.linalg.norm(p-delta)/tol),float(np.linalg.norm(m+delta)/tol))


@dataclass(frozen=True)
class Point:
    fraction: float
    status: str
    errors: tuple[float,float] | None

    @property
    def ready(self):
        return self.status=="ready"


@dataclass(frozen=True)
class Plane:
    address: tuple[int,int]
    status: str
    prior_event: str
    action: h.PlaneAction | None
    stock: tuple[float,...]
    points: tuple[Point,...]
    levels: tuple[float,...]
    mode: str | None

    @property
    def identity(self):
        return h._digest(self.address,self.status,self.prior_event,
            None if self.action is None else self.action.identity,self.stock,
            [asdict(z) for z in self.points],self.levels,self.mode)

    @property
    def worst_error(self):
        if not self.levels:return None
        return max(max(p.errors) for p in self.points if p.fraction in self.levels)

    @property
    def physical_ticks(self):
        return 4*len(self.levels)


@dataclass(frozen=True)
class Plan:
    receiver_id: str
    bank_id: str
    boundary_id: str
    base_policy: t.ThresholdPolicy
    policy: Policy
    planes: tuple[Plane,...]
    selected: Plane | None

    @property
    def identity(self):
        return h._digest("hmt10-plan-v1",self.receiver_id,self.bank_id,self.boundary_id,
            asdict(self.base_policy),asdict(self.policy),[p.identity for p in self.planes],
            None if self.selected is None else self.selected.identity)

    @property
    def threshold(self):
        return None if self.selected is None else replace(self.base_policy,levels=self.selected.levels)


def _plane(receiver,b,action,address,threshold,policy):
    event=b.frame.status(receiver.zones[address[0]])
    if action is None:return Plane(address,"no_transport",event,None,(),(),(),None)
    norm=float(np.linalg.norm(b.initial.cue))
    # HMT4 remains the sole chemistry/norm authority, including its exact
    # scale floor. Compute a dense fixed lattice preview without pretending
    # it is a physical HMT4 sweep (the latter takes <=8 points).
    stock=t.plan_amplitudes(receiver,action,b.post,cue_norm=norm,policy=threshold)
    fractions=tuple(sorted(set(GRID+threshold.levels)))
    points=[]
    for f in fractions:
        # A low singleton can be admissible even when a whole HMT4 plan is
        # not; the same cap and scale floors are shared by all schedules.
        if stock.status=="chemistry_closed":
            status="chemistry_closed";err=None
        elif (f>min(stock.chemistry_cap,stock.norm_cap) or action.scale*f<EPS
                or np.linalg.norm(action.native_delta)*f<=EPS):
            status="outside_budget";err=None
        else:
            q=t.scaled_action(receiver,action,f)
            err=roundoff(b.initial.cue,q.native_delta)
            status="ready" if err is not None and max(err)<=1. else "fp32_refused"
        points.append(Point(f,status,err))
    ready={p.fraction:p for p in points if p.ready}
    levels=stock.levels
    if (stock.status=="ready" and all(f in ready for f in levels)
            and 4*len(levels)<=policy.max_probe_ticks):
        return Plane(address,"ready",event,action,stock.levels,tuple(points),levels,"stock")
    # Three *consecutive on a predeclared uniform grid* samples, not three
    # positive observations chosen later. Seek widest measurable bracket;
    # then numerical headroom; deterministic tie-break on lower start.
    candidates=[l for l in TRIPLES if all(f in ready for f in l)]
    if candidates:
        levels=min(candidates,key=lambda l:(-(l[-1]-l[0]),
                    max(max(ready[f].errors) for f in l),l))
        actual=t.plan_amplitudes(receiver,action,b.post,cue_norm=norm,
                                policy=replace(threshold,levels=levels))
        if actual.status!="ready" or actual.levels!=levels:
            raise RuntimeError("lattice and original HMT4 budget disagree")
        return Plane(address,"ready",event,action,stock.levels,tuple(points),levels,"lattice")
    status=("chemistry_closed" if stock.status=="chemistry_closed" else
            "no_complete_fp32_ladder" if sum(p.status in ("ready","fp32_refused") for p in points)>=3
            else "insufficient_amplitude_budget")
    return Plane(address,status,event,action,stock.levels,tuple(points),(),None)


def propose(receiver,bank,boundary,*,policy=Policy()):
    """Target-free all-plane audit. Original HMT4 schedule wins when feasible."""
    s.validate_bank(receiver,bank)
    state,receipt=s.boundary_state(receiver,boundary)
    if not isinstance(policy,Policy):raise ValueError("explicit exploration policy")
    actions=h.transport_actions(receiver,boundary.before,state,receipt,
                                 max_native_norm=bank.policy.planning.max_native_norm)
    lookup={(q.module,q.plane):q for q in actions}
    planes=tuple(_plane(receiver,boundary,lookup.get((m,p)),(m,p),bank.atlas.threshold_policy,policy)
                 for m in range(h.M) for p in range(h.P))
    available=[p for p in planes if p.status=="ready"]
    # Existing acquired planes are never repurposed by autonomous discovery.
    available=[p for p in available if not bank.atlas.slots[p.address[0]*h.P+p.address[1]]]
    ranked=sorted(available,key=lambda p:(p.mode!="stock",-(p.levels[-1]-p.levels[0]),
                                          p.worst_error,p.address))
    return Plan(receiver.identity,bank.identity,boundary.identity,bank.atlas.threshold_policy,
                policy,planes,ranked[0] if ranked else None)


def locked_plane(receiver,bank,boundary,address,threshold,*,policy=Policy()):
    """Prospective repeat, never select other fractions or plane on failure."""
    s.validate_bank(receiver,bank)
    base=bank.atlas.threshold_policy
    if not isinstance(threshold,t.ThresholdPolicy) or replace(threshold,levels=base.levels)!=base:
        raise ValueError("only a predeclared amplitude schedule may differ")
    if 4*len(threshold.levels)>policy.max_probe_ticks:raise ValueError("locked physical budget")
    state,receipt=s.boundary_state(receiver,boundary)
    actions=h.transport_actions(receiver,boundary.before,state,receipt,
                                 max_native_norm=bank.policy.planning.max_native_norm)
    address=tuple(a._int(i,"locked address") for i in address)
    if len(address)!=2 or address[0]>=h.M or address[1]>=h.P:raise ValueError("locked plane address")
    q=next((v for v in actions if (v.module,v.plane)==address),None)
    p=_plane(receiver,boundary,q,address,threshold,policy)
    if p.mode=="stock" and p.levels==threshold.levels:return p
    # A shorter admitted prefix or an alternate lattice is not confirmation.
    return replace(p,status="locked_ladder_refused" if q is not None else p.status,
                   levels=(),mode=None)


def _check_sweep(receiver,b,plane,threshold,sweep,origin):
    if (plane is None or plane.action is None or not plane.levels
        or sweep.origin!=origin or sweep.anchor_sha!=b.anchor or sweep.chemistry!=b.post
        or sweep.action.identity!=plane.action.identity
        or tuple(z.fraction for z in sweep.samples)!=plane.levels
        or any(z.probe.base.vocabulary!=b.vocabulary or
               not np.array_equal(z.probe.base.cue,b.initial.cue) for z in sweep.samples)):
        raise ValueError("raw sweep not bound to precommitted plan and sensory boundary")
    t._check_schedule(receiver,sweep,threshold)


@dataclass(frozen=True)
class Outcome:
    target: int
    threshold_status: str
    smooth_statuses: tuple[str,...]
    bracket: tuple[float,...] | None
    minimum_gain: float | None


def inspect(receiver,bank,boundary,plan,sweep):
    """Post-observation candidate discovery, not evidence of acquired skill.

    Only actual non-EOS plus winners are candidates (<=8); no hand-picked
    logits, no all-vocabulary quadratic ranking, no target before rollout.
    """
    expected=propose(receiver,bank,boundary,policy=plan.policy)
    if expected.identity!=plan.identity:raise ValueError("changed discovery plan")
    _check_sweep(receiver,boundary,expected.selected,expected.threshold,sweep,bank.atlas.origin)
    winners={z.probe.plus.vocabulary[int(np.argmax(z.probe.plus.scores))] for z in sweep.samples}
    results=[]
    for target in sorted(winners-{boundary.eos}):
        ev=t.assess_sweep(receiver,sweep,target=target,policy=expected.threshold)
        smooth=tuple(h.assess_probe(receiver,t.scaled_action(receiver,sweep.action,z.fraction),
                       z.probe,target=target,policy=h.CreditPolicy(min_gain=expected.threshold.min_gain,
                       protected_slack=expected.threshold.protected_slack)).status for z in sweep.samples)
        positives=[l for l in ev.levels if l.fraction in ev.confirmed_levels]
        gain=min(l.gain for l in positives) if positives else None
        results.append(Outcome(target,ev.status,smooth,ev.bracket,gain))
    return tuple(results)


@dataclass(frozen=True)
class Hypothesis:
    """Raw discovery plus exact schedule; deliberately not an engram."""
    boundary: s.Boundary
    plan: Plan
    sweep: t.Sweep
    target: int

    @property
    def identity(self):
        return h._digest("hmt10-hypothesis-v1",self.boundary.identity,self.plan.identity,self.target,
            t._json_data(self.sweep))


def discover(receiver,bank,boundary,plan,sweep):
    outcomes=inspect(receiver,bank,boundary,plan,sweep)
    candidates=[v for v in outcomes if v.threshold_status=="bracketed_threshold"]
    if not candidates:return None,outcomes
    best=min(candidates,key=lambda v:(-v.minimum_gain,v.target))
    return Hypothesis(boundary,plan,sweep,best.target),outcomes


def validate_hypothesis(receiver,discovery_bank,hypothesis):
    if not isinstance(hypothesis,Hypothesis):raise ValueError("raw discovery hypothesis required")
    q,_=discover(receiver,discovery_bank,hypothesis.boundary,hypothesis.plan,hypothesis.sweep)
    if q is None or q.identity!=hypothesis.identity:
        raise ValueError("hypothesis not supported by raw exploratory threshold")


def acquire(receiver,discovery_bank,bank,hypothesis,phase,factor,fit,held,protected,fresh,*,commit_chemistry):
    """HMT9 qualification using independent *locked* HMT4 panels only."""
    validate_hypothesis(receiver,discovery_bank,hypothesis)
    s.validate_bank(receiver,bank)
    plan=hypothesis.plan
    if (bank.atlas.origin!=discovery_bank.atlas.origin or bank.policy!=discovery_bank.policy
            or bank.atlas.threshold_policy!=plan.threshold
            or bank.atlas.policy!=discovery_bank.atlas.policy):
        raise ValueError("confirmation bank must freeze discovered threshold schedule")
    fit,held,protected=map(tuple,(fit,held,protected))
    end=hypothesis.sweep.samples[-1].probe.base.frames[-1].tick
    for row in fit+held+protected+(fresh,):
        if not isinstance(row,s.AtomicCase):raise ValueError("raw independent atomic case required")
        b=row.boundary
        if (b.post.tick<=end or b.form==hypothesis.boundary.form or b.anchor==hypothesis.boundary.anchor
                or b.vocabulary!=hypothesis.boundary.vocabulary
                or s.g._role_sha(b.role)!=s.g._role_sha(hypothesis.boundary.role)
                or b.modules!=hypothesis.boundary.modules):
            return bank,s.Acquisition("discovery_reuse_or_context_change",bank.identity,bank.identity)
        p=locked_plane(receiver,discovery_bank,b,plan.selected.address,plan.threshold,policy=plan.policy)
        _check_sweep(receiver,b,p,plan.threshold,row.learning.sweep,bank.atlas.origin)
    if any(v.learning.target!=hypothesis.target for v in fit+held+(fresh,)):
        return bank,s.Acquisition("unmatched_discovery_objective",bank.identity,bank.identity)
    return s.acquire(receiver,bank,phase,factor,fit,held,protected,fresh,commit_chemistry=commit_chemistry)
