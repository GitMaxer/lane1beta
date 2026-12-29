"""RFC-08: recurrent, information/energy-ranked physical frontier acquisition.

No source placement, inspection oracle, or predicted edge receipt. A task
success is latched before optional exploration begins from that same actual
state. All attempts (including blocked and known transit) consume energy.
"""
from collections import defaultdict, Counter
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from types import MappingProxyType
import math
import numpy as np

from recurrent_planning import (RecurrentSession, PlanEdge, ActionRequest, Decision,
                                SearchBudget, GeometricPlanner, _hash, _int, _nonnegative)
from predictive_affordance import AffordancePlanner, PrequentialGate, Estimate, HEADS


@dataclass(frozen=True)
class FrontierChoice:
    prefix: tuple
    source: str
    relation: str
    expected: str | None
    energy: float
    score: float
    information: float
    probability: float | None


@dataclass(frozen=True)
class FrontierResult:
    choice: FrontierChoice | None
    expansions: int
    generated: int
    candidates: int
    bounded: bool


def select_frontier(catalog,ledger,start,ticket,budget,*,mode="epistemic",rng=None,epsilon=.10):
    """Enumerate unknown actions through confirmed-only prefixes.

    Bound expansions/generated/actions/energy. Never move the state here.
    Random control samples the very same reachable candidate set with
    inverse-cost weights; active mode uses a cost-normalized heuristic,
    with explicit random exploration over eligible candidates.
    """
    if (ledger.catalog is not catalog or ticket.scope!=catalog.scope or ticket.catalog is not catalog or start not in catalog.positions
            or mode not in ("epistemic","uniform","novelty") or not _nonnegative(epsilon) or epsilon>1):
        raise ValueError("invalid acquisition scope or policy")
    if mode!="novelty" and rng is None:raise ValueError("explicit exploration RNG required")
    if not budget.max_expansions or not budget.max_generated or not budget.max_steps or budget.max_unknown<1:
        return FrontierResult(None,0,0,0,True)
    serial=count();heap=[(0.,0,next(serial),start,())]
    labels=defaultdict(list);labels[start]=[(0,0.)]
    offers={};exp=0;gen=1;bounded=False
    while heap:
        energy,depth,_,node,path=heappop(heap)
        if (depth,energy) not in labels[node] or depth>=budget.max_steps:continue
        if exp>=budget.max_expansions:bounded=True;break
        exp+=1
        for r,cost in catalog.costs.items():
            if gen>=budget.max_generated:bounded=True;break
            gen+=1
            if energy+cost>budget.max_energy:continue
            k=node,r;e=ledger.edge(*k)
            if e is None:
                offer=(energy+cost,depth,path)
                if k not in offers or offer[:2]<offers[k][:2]:offers[k]=offer
            elif e.status=="observed" and depth+1<budget.max_steps:
                ne=energy+cost;nd=depth+1;bucket=labels[e.destination]
                if not any(d<=nd and ec<=ne+1e-12 for d,ec in bucket):
                    labels[e.destination]=[(d,ec) for d,ec in bucket if not(nd<=d and ne<=ec+1e-12)]+[(nd,ne)]
                    heappush(heap,(ne,nd,next(serial),e.destination,path+(PlanEdge(node,r,e.destination,"observed",e.event_ids),)))
        if bounded:break
    if not offers:return FrontierResult(None,exp,gen,0,bounded)
    # Diminishing returns across the observed feature cells in this world.
    covered=Counter((k[1],ticket.values[k].cell) for k in ticket.values if ledger.edge(*k) is not None)
    scale=max(1e-12,max(v.leverage for v in ticket.values.values()))
    ranked=[]
    for k,(cost,depth,path) in sorted(offers.items()):
        v=ticket.values[k];novelty=(v.leverage/scale)/math.sqrt(1+covered[k[1],v.cell])
        if mode=="novelty":information=novelty
        else:information=.60*novelty+.85*v.disagreement/math.log(2)+.25*v.entropy/math.log(2)
        # Escape from the *imagined* destination is only a soft preference;
        # unknown or conflicting actual future outcomes remain unknown.
        score=information*(.35+.65*v.escape)/cost
        ranked.append(FrontierChoice(path,k[0],k[1],catalog.proposals[k].target,float(cost),float(score),float(information),None))
    weights=np.array([1/c.energy for c in ranked]);weights/=weights.sum()
    best=max(range(len(ranked)),key=lambda i:(ranked[i].score,-ranked[i].energy,-i))
    if mode=="uniform":
        ix=int(rng.choice(len(ranked),p=weights));prob=float(weights[ix])
    elif mode=="epistemic":
        ix=int(rng.choice(len(ranked),p=weights)) if rng.random()<epsilon else best
        prob=float(epsilon*weights[ix]+(1-epsilon)*int(ix==best))
    else:ix=best;prob=1.
    q=ranked[ix]
    choice=FrontierChoice(q.prefix,q.source,q.relation,q.expected,q.energy,q.score,q.information,prob)
    return FrontierResult(choice,exp,gen,len(ranked),bounded)


class TicketRiskPlanner(AffordancePlanner):
    """Reuse the frozen prequential score table in the actual risk planner.

    No second feature/head pass; all RFC-06 search/monitor semantics are
    inherited unchanged. A missing active expert yields all abstentions.
    """
    def __init__(self,catalog,ticket,*,risk_weight=2.,return_weight=0.,cache_entries=8):
        if (ticket.catalog is not catalog or ticket.scope!=catalog.scope
                or ticket.snapshot.bank_snapshot!=catalog.bank.snapshot
                or not _nonnegative(risk_weight) or not _nonnegative(return_weight)):
            raise ValueError("invalid ticket planner scope")
        GeometricPlanner.__init__(self,catalog,cache_entries=cache_entries)
        self.model=ticket.snapshot;self.cue=ticket.cue
        self.risk_weight=float(risk_weight);self.return_weight=float(return_weight)
        ident=ticket.snapshot.expert_id
        if ident is not None:
            self.scores=ticket.predictions[ident]
        else:
            self.scores=MappingProxyType({k:MappingProxyType({t:Estimate(None,ticket.priors.get((k[1],t),.5),"epistemic_abstention")
                                                            for t in HEADS}) for k in catalog.proposals})
        self.score_evaluations=0;self.score_operator_macs=0;self.shared_scores=len(self.scores)
        self.monitor=PrequentialGate(catalog,self.scores)
        self.risks=MappingProxyType({k:self._risk(v) for k,v in self.scores.items()})


class ExperienceSession(RecurrentSession):
    """RFC-05 session with optional post-goal acquisition.

    A single initial observation and a single ledger. Exploration keeps
    the existing feedback request/accept handshake. Goal success is observed
    and latched; exploratory movement cannot fake reaching the goal.
    """
    def __init__(self,planner,ledger,observation,goal,ticket,*,mode="epistemic",rng=None,
                 max_extra_attempts=12,epsilon=.10,**kwargs):
        if (ticket.scope!=ledger.catalog.scope or ticket.catalog is not ledger.catalog or mode not in ("epistemic","uniform","novelty")
                or not _int(max_extra_attempts) or not _nonnegative(epsilon) or epsilon>1
                or mode!="novelty" and rng is None):
            raise ValueError("invalid experience configuration")
        super().__init__(planner,ledger,observation,goal,**kwargs)
        self.ticket=ticket;self.mode=mode;self.rng=rng;self.max_extra_attempts=max_extra_attempts;self.epsilon=epsilon
        self.goal_attempts=None;self.goal_energy=None;self.choices=[];self.experience_expansions=0;self.experience_generated=0;self.frontier_scores=0;self.coverage_checks=0
        self._selected=None

    def decide(self):
        if self.goal_attempts is not None:raise ValueError("mission already latched; call explore")
        d=super().decide()
        if d.status=="goal_observed":
            self.goal_attempts=len(self.history);self.goal_energy=self.energy
        return d

    def explore(self):
        if self.goal_attempts is None:raise ValueError("no observed goal arrival")
        if not self.allow_probe:return Decision("acquisition_disabled",None,None)
        if self.pending is not None:return Decision("awaiting_observation",self.pending,None)
        if self.conflict:return Decision("evidence_conflict",None,None)
        extra=len(self.history)-self.goal_attempts
        if extra>=self.max_extra_attempts or len(self.history)>=self.max_attempts or self.ledger.remaining<=0:
            return Decision("acquisition_budget",None,None)
        b=self._budget()
        from dataclasses import replace
        b=replace(b,max_steps=min(b.max_steps,self.max_extra_attempts-extra))
        if not b.max_expansions or not b.max_generated or not b.max_steps or not b.max_unknown or b.max_energy<=0:
            return Decision("acquisition_budget",None,None)
        c=self.planner.catalog
        # Continue a previously chosen observed prefix instead of resampling
        # at every transit step (which can lead to oscillation).
        q=self._selected
        if q is not None:
            prefix=q.prefix
            # At the current state the remaining path must still be witnessed.
            if ((prefix and prefix[0].source!=self.node) or (not prefix and q.source!=self.node)
                    or self.ledger.edge(q.source,q.relation) is not None or len(prefix)+1>b.max_steps
                    or sum(c.costs[e.relation] for e in prefix)+c.costs[q.relation]>b.max_energy
                    or any(self.ledger.edge(e.source,e.relation) is None
                           or self.ledger.edge(e.source,e.relation).status!="observed"
                           or self.ledger.edge(e.source,e.relation).destination!=e.destination for e in prefix)):
                q=None;self._selected=None
        if q is None:
            found=select_frontier(c,self.ledger,self.node,self.ticket,b,mode=self.mode,rng=self.rng,epsilon=self.epsilon)
            self.expansions+=found.expansions;self.generated+=found.generated
            self.experience_expansions+=found.expansions;self.experience_generated+=found.generated
            self.frontier_scores+=found.candidates;self.coverage_checks+=len(self.ticket.values) if found.candidates else 0
            q=found.choice
            if q is None:return Decision("no_reachable_frontier",None,None)
            self.choices.append(q);self._selected=q
        if q.prefix:
            pe=q.prefix[0];r=pe.relation;expected=pe.destination;kind="observed_step"
        else:r=q.relation;expected=q.expected;kind="probe"
        if c.costs[r]>b.max_energy:return Decision("acquisition_budget",None,None)
        m=c.bank.model(r).operator.macs+c.bank.dim+c.frame.macs
        if m>self.max_total_integration_macs-self.integration_macs:return Decision("integration_budget",None,None)
        self.integration_macs+=m
        req=ActionRequest(_hash(c.scope,self.initial_event,len(self.history),self.ledger.version,self.node,r),
                          c.scope,self.node,r,expected,kind,self.ledger.version)
        self.pending=req
        return Decision("experience_requested",req,None)

    def accept(self,feedback):
        result=super().accept(feedback)
        q=self._selected
        if self.goal_attempts is not None and q is not None:
            if q.prefix and result.outcome=="traversed" and result.actual==q.prefix[0].destination:
                self._selected=FrontierChoice(q.prefix[1:],q.source,q.relation,q.expected,q.energy,q.score,q.information,q.probability)
            else:self._selected=None
        return result
