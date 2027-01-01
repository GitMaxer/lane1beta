"""Detached prospective opportunity-aligned credit contract. No runtime writes.

A physiological opportunity is defined BEFORE adaptive treatment by a matched
source-free stock anchor. An observed zero is not missing instrumentation.
Every mandatory slot and source stays in all-attempt reporting. The legacy
positive-every-slot criterion remains visible and is never silently replaced.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np

ARMS=('adaptive','chemical_frozen','sham')

def _n(v):
    if type(v) is not int or v<0:raise ValueError('exact nonnegative integer required')
    return v

@dataclass(frozen=True)
class Slot:
    index:int
    active:tuple
    spikes:tuple
    mesh:int
    dose:tuple
    atp:float
    ado:float
    def __post_init__(self):
        _n(self.index);_n(self.mesh)
        if type(self.active) is not tuple or tuple(sorted(set(self.active)))!=self.active or not self.active or any(type(z) is not int or not 0<=z<len(self.spikes) for z in self.active):raise ValueError('invalid native route inventory')
        if type(self.spikes) is not tuple or type(self.dose) is not tuple or len(self.spikes)!=len(self.dose) or not 2<=len(self.spikes)<=8 or any(_n(v)!=v for v in self.spikes) or any(type(v) is not Fraction or v<0 for v in self.dose):raise ValueError('exact observed spikes and dose required')
        if any(self.spikes[z] or self.dose[z] for z in range(len(self.spikes)) if z not in self.active):raise ValueError('inactive zone activity/dose')
        if not np.isfinite([self.atp,self.ado]).all() or not (0<=self.atp<=1 and 0<=self.ado<=1):raise ValueError('invalid observed chemistry')
    @property
    def event(self):return sum(self.spikes)>0 and self.mesh>0
    @property
    def total(self):return sum(self.dose,Fraction())

@dataclass(frozen=True)
class Window:
    """Independent physical observations from a trusted native adapter required.
    `None` represents unobserved mandatory slot, never an observed quiet slot.
    This detached validator cannot authenticate physical truth from input objects.
    """
    arm:str
    owner:str
    seed:int
    state:str
    rng:str
    source:str
    context:str
    h_sha:str
    factual_support:bool
    route:str
    stimulus:str
    clock_start:int
    initial_atp:tuple
    initial_ado:tuple
    plan_pin:str
    slots:tuple
    quality:int|None=None
    quality_pin:str|None=None
    nonempty:bool|None=None
    eos:bool|None=None
    quality_ticks:int|None=None
    def __post_init__(self):
        _n(self.seed);_n(self.clock_start)
        if type(self.initial_atp) is not tuple or type(self.initial_ado) is not tuple or len(self.initial_atp)!=len(self.initial_ado) or not 2<=len(self.initial_atp)<=8 or not all(np.isfinite(v) and 0<=v<=1 for v in self.initial_atp+self.initial_ado):raise ValueError('initial native physiology required')
        if self.arm not in ARMS+('anchor',) or any(type(x) is not str or not x for x in (self.owner,self.state,self.rng,self.source,self.context,self.h_sha,self.route,self.stimulus,self.plan_pin)) or type(self.factual_support) is not bool or type(self.slots) is not tuple or not self.slots:raise ValueError('invalid window inventory')
        if any(s is not None and (type(s) is not Slot or s.index!=i) for i,s in enumerate(self.slots)):raise ValueError('invalid mandatory slot position')
        if self.quality is None:
            if any(v is not None for v in (self.quality_pin,self.nonempty,self.eos,self.quality_ticks)):raise ValueError('partial quality evidence')
        elif type(self.quality) is not int or self.quality not in (0,1) or type(self.nonempty) is not bool or type(self.eos) is not bool or type(self.quality_pin) is not str or not self.quality_pin or type(self.quality_ticks) is not int or self.quality_ticks<1 or (self.quality==1 and not (self.nonempty and self.eos)):
            raise ValueError('native content+EOS quality receipt inconsistent')

@dataclass(frozen=True)
class Schedule:
    """Predeclare response window, anchor response mask, and dose tolerances.

    Tolerance is physical intervention units, not an outcome-tuned percentage.
    Exact dose matching is the default. At least one anchor opportunity must
    occur within the intervention slots; later response slots are retained.
    """
    nslots:int
    intervention:tuple
    mask:tuple
    anchor_state:str
    anchor_rng:str
    anchor_seed:int
    anchor_owner:str
    minimum:int=1
    dose_tol:Fraction=Fraction()
    def __post_init__(self):
        if type(self.nslots) is not int or self.nslots<1 or type(self.minimum) is not int or not 1<=self.minimum<=self.nslots or type(self.intervention) is not tuple or tuple(sorted(set(self.intervention)))!=self.intervention or not self.intervention or any(type(i) is not int or not 0<=i<self.nslots for i in self.intervention) or type(self.mask) is not tuple or len(self.mask)!=self.nslots or any(type(v) is not bool for v in self.mask) or type(self.dose_tol) is not Fraction or self.dose_tol<0:raise ValueError('invalid prespecified schedule')
        if not all(type(v) is str and v for v in (self.anchor_state,self.anchor_rng,self.anchor_owner)) or _n(self.anchor_seed)!=self.anchor_seed:raise ValueError('invalid anchor identity')

    @classmethod
    def from_anchor(cls,anchor,intervention,*,minimum=1,dose_tol=Fraction()):
        if type(anchor) is not Window or anchor.arm!='anchor' or anchor.source!='__neutral__' or any(s is None for s in anchor.slots) or any(s.total for s in anchor.slots) or anchor.quality is not None:raise ValueError('complete independent no-intervention anchor required')
        return cls(len(anchor.slots),intervention,tuple(s.event for s in anchor.slots),anchor.state,anchor.rng,anchor.seed,anchor.owner,minimum,dose_tol)

@dataclass(frozen=True)
class Attempt:
    source:str
    phase:str
    anchor:Window|None
    schedule:Schedule
    adaptive:Window|None
    chemical_frozen:Window|None
    sham:Window|None
    prior_quality:int|None=None
    prior_pin:str|None=None

@dataclass(frozen=True)
class Assessment:
    source:str
    phase:str
    mandatory:int
    anchor_opportunities:int
    anchor_nonopportunity:int
    observed:tuple
    eventful:tuple
    original_strict:bool
    opportunity_pass:bool
    quality_observed:bool
    quality:tuple
    credit_eligible:bool
    reason:str


def assess(attempt):
    if type(attempt) is not Attempt or attempt.phase not in ('old','new') or type(attempt.source) is not str or not attempt.source:raise ValueError('invalid preregistered source attempt')
    if attempt.prior_quality is None:
        if attempt.prior_pin is not None:raise ValueError('partial prior quality receipt')
    elif type(attempt.prior_quality) is not int or attempt.prior_quality not in (0,1) or type(attempt.prior_pin) is not str or not attempt.prior_pin:raise ValueError('invalid prior quality receipt')
    s=attempt.schedule;a=attempt.anchor;arms=(attempt.adaptive,attempt.chemical_frozen,attempt.sham)
    if type(s) is not Schedule:raise ValueError('preregistered schedule required')
    for i,w in enumerate(arms):
        if w is not None and (type(w) is not Window or w.arm!=ARMS[i] or w.source!=attempt.source or len(w.slots)!=s.nslots):raise ValueError('wrong source arm/slot inventory')
    count=sum(s.mask)
    obs=tuple(0 if w is None else sum(v is not None for v in w.slots) for w in arms)
    evt=tuple(0 if w is None else sum(bool(v and v.event) for v in w.slots) for w in arms)
    strict=all(w is not None and all(v is not None and sum(v.spikes)>0 for v in w.slots) for w in arms)
    q=tuple(None if w is None else w.quality for w in arms);qobserved=all(v is not None for v in q)
    def out(op,credit,reason):return Assessment(attempt.source,attempt.phase,s.nslots,count,s.nslots-count,obs,evt,strict,op,qobserved,q,credit,reason)
    if a is None:return out(False,False,'missing_anchor_attempt')
    if type(a) is not Window or a.arm!='anchor' or a.source!='__neutral__' or (a.state,a.rng,a.seed,a.owner)!=(s.anchor_state,s.anchor_rng,s.anchor_seed,s.anchor_owner) or len(a.slots)!=s.nslots or any(v is None or v.total for v in a.slots) or tuple(v.event for v in a.slots)!=s.mask:raise ValueError('anchor schedule mismatch')
    if any(w is None for w in arms) or any(v!=s.nslots for v in obs):return out(False,False,'missing_mandatory_slot_or_arm')
    if count<s.minimum or not any(s.mask[i] for i in s.intervention):return out(False,False,'no_preregistered_anchor_opportunity')
    x,y,z=arms
    # Same-source, same initial state/seed/RNG and structured factual support.
    # Distinct experimental arms may be disposable clones, but state pins match.
    if any((w.seed,w.state,w.rng,w.context,w.stimulus,w.clock_start,w.initial_atp,w.initial_ado)!=(a.seed,a.state,a.rng,a.context,a.stimulus,a.clock_start,a.initial_atp,a.initial_ado) for w in arms) or len({(w.context,w.h_sha,w.route) for w in arms})!=1 or not all(w.factual_support for w in arms):return out(False,False,'state_route_or_full_support_mismatch')
    # All slots included, including zero response and all quiet slots.  Do not
    # condition on opportunities opened by adaptive treatment itself.
    if any(tuple(v.active for v in w.slots)!=tuple(v.active for v in a.slots) for w in arms):return out(False,False,'active_route_mismatch')
    if any(max(w.slots[i].total for w in arms)-min(w.slots[i].total for w in arms)>s.dose_tol for i in range(s.nslots)) or max(sum(v.total for v in w.slots) for w in arms)-min(sum(v.total for v in w.slots) for w in arms)>s.dose_tol or any(w.slots[i].total>0 for i in range(s.nslots) if i not in s.intervention for w in arms):return out(False,False,'unmatched_slot_dose')
    if not any(x.slots[i].total>0 for i in s.intervention):return out(False,False,'zero_intervention')
    if any(not all(w.slots[i].event for i in range(s.nslots) if s.mask[i]) for w in arms):return out(False,False,'missing_response_in_anchor_opportunity')
    # Do not require spikes on genuinely quiet nonopportunity slots; their
    # observed zero and actual dose remain part of the denominator and receipt.
    if not all(any(v.event for v in w.slots) for w in arms):return out(False,False,'zero_whole_window_response')
    # Predeclared finite tolerance may support a diagnostic comparison, but
    # only bit-exact realized total/slot dose can yield a causal gain proposal.
    if any(len({w.slots[i].total for w in arms})!=1 for i in range(s.nslots)):return out(True,False,'tolerated_nonexact_dose_diagnostic_only')
    if not qobserved:return out(True,False,'no_native_quality_outcome')
    if len({w.quality_ticks for w in arms})!=1:return out(True,False,'generation_budget_mismatch')
    if not (x.nonempty and x.eos):return out(True,False,'empty_or_incomplete_adaptive_response')
    if len({w.owner for w in (a,)+arms})!=4 or len({w.plan_pin for w in arms})!=3:return out(True,False,'nonindependent_owner_or_controller_plan')
    def fractions(w):
        total=sum(v.total for v in w.slots);return tuple(sum(v.dose[z] for v in w.slots)/total for z in range(len(w.slots[0].dose)))
    if fractions(x) in (fractions(y),fractions(z)):return out(True,False,'no_realized_zone_gain_contrast')
    return out(True,True,'eligible_for_panel_gate_not_automatic_update')


def panel(attempts,expected):
    """All-attempt, old-preservation + new-benefit gate. No subset promotion.

    Bounds for missing quality use [-1,+1] paired score differences. A missing
    arm, a known empty outcome, and failed physical opportunity remain distinct.
    Strict and opportunity eligibility are both visible; they cannot be silently
    substituted. The result is a detached proposal criterion, not physical proof.
    """
    attempts=tuple(attempts); expected=tuple(expected)
    if not expected or any(type(x) is not tuple or len(x)!=2 or x[1] not in ('old','new') for x in expected) or len({x[0] for x in expected})!=len(expected) or {x[1] for x in expected}!={'old','new'}:raise ValueError('independent source inventory with both old/new required')
    if len(attempts)!=len(expected) or {(a.source,a.phase) for a in attempts}!=set(expected):raise ValueError('every preregistered attempt must be included exactly once')
    rows=tuple(assess(a) for a in attempts);n=len(rows)
    def bounds(j):
        # Sharp binary-outcome identification bounds given whichever arm was
        # actually observed; no complete-case filtering or imputation.
        lo=hi=0
        for r in rows:
            a,b=r.quality[0],r.quality[j]
            lo+=(0 if a is None else a)-(1 if b is None else b)
            hi+=(1 if a is None else a)-(0 if b is None else b)
        return lo/n,hi/n
    old=[r for r in rows if r.phase=='old'];new=[r for r in rows if r.phase=='new']
    prior={a.source:a.prior_quality for a in attempts}
    old_preserved=all(prior[r.source]==1 and r.quality_observed and r.quality[0]==1 and r.quality[0]>=max(r.quality[1:]) for r in old)
    new_baseline=all(prior[r.source]==0 for r in new)
    new_gain=all(r.quality_observed for r in new) and all(sum(r.quality[0]-r.quality[j] for r in new)>0 for j in (1,2))
    gate=all(r.credit_eligible for r in rows) and old_preserved and new_baseline and new_gain
    def fractions(w):
        total=sum(v.total for v in w.slots);return tuple(sum(v.dose[z] for v in w.slots)/total for z in range(len(w.slots[0].dose)))
    proposals={}
    if gate:
        # Exact realized allocation contrast, averaged across both controls.
        # This is dW/eta before the Y430 feature outer product and transaction.
        for attempt in attempts:
            x,y,z=attempt.adaptive,attempt.chemical_frozen,attempt.sham
            fa,fb,fc=map(fractions,(x,y,z));u,v,w=x.quality,y.quality,z.quality
            proposals[attempt.source]=tuple(((u-v)*(a-b)+(u-w)*(a-c))/2 for a,b,c in zip(fa,fb,fc))
    return dict(attempts=n,legacy_strict=sum(r.original_strict for r in rows),opportunity_eligible=sum(r.opportunity_pass for r in rows),quality_observed=sum(r.quality_observed for r in rows),credit_eligible=sum(r.credit_eligible for r in rows),old_preserved=old_preserved,new_baseline_confirmed=new_baseline,new_gain_both=new_gain,gain_credit_proposal=proposals,paired_quality_bounds_frozen=bounds(1),paired_quality_bounds_sham=bounds(2),panel_gate=gate,rows=rows)
