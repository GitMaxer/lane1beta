"""RFC-09: return-constrained, evidence-scoped recurrent acquisition.

A reserve is conditional on the actual blocked/nominal outcome and the observed
graph remaining stable. Redirects/conflicts may break it. Predictive routes are
hypotheses, never evidence. All return movements require external feedback.
"""
from collections import defaultdict, Counter
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from itertools import count
from types import MappingProxyType
import math
import numpy as np

from experience_acquisition import ExperienceSession
from recurrent_planning import (RecurrentSession, PlanEdge, ActionRequest, Decision,
                                _hash, _int, _nonnegative)


@dataclass(frozen=True)
class ReturnPath:
    edges: tuple
    energy: float
    risk: float
    unknown: int
    macs: int


@dataclass(frozen=True)
class ReturnAtlas:
    scope: str
    ledger: object
    version: int
    goal: str
    paths: object
    expansions: int
    generated: int
    scans: int
    bounded: bool

    def query(self,ledger,node,*,steps,energy,risk,unknown,macs,exclude=None):
        if ledger is not self.ledger or ledger.catalog.scope!=self.scope or ledger.version!=self.version:
            raise ValueError("stale return atlas")
        choices=[q for q in self.paths.get(node,()) if len(q.edges)<=steps and q.energy<=energy+1e-10
                 and q.risk<=risk+1e-10 and q.unknown<=unknown and q.macs<=macs
                 and not any((e.source,e.relation)==exclude for e in q.edges)]
        # Lexicographic preference for less risk, then cheaper return.
        return min(choices,key=lambda p:(p.risk,p.energy,len(p.edges),p.unknown,p.macs,
                                        tuple((e.source,e.relation) for e in p.edges)),default=None)


def action_macs(c,r):
    return c.bank.model(r).operator.macs+c.bank.dim+c.frame.macs


def _dominates(a,b):
    return (len(a.edges)<=len(b.edges) and a.energy<=b.energy+1e-12
            and a.risk<=b.risk+1e-12 and a.unknown<=b.unknown and a.macs<=b.macs)


_GLOBAL=object()


def _prediction(ticket,k,expert_id=_GLOBAL):
    ident=ticket.snapshot.expert_id if expert_id is _GLOBAL else expert_id
    if ident is None:return None,None
    row=ticket.predictions[ident][k]
    return row["available"].probability,row["nominal"].probability


def build_return_atlas(c,ledger,ticket,goal,budget,*,predictive=False,min_nominal=.45,max_risk=.95,expert_id=_GLOBAL):
    """Bounded reverse Pareto search. All labels retain actual edge provenance.

    Return risk is sum of 1-p for unknown nominal steps, an engineering
    score (not a calibrated union probability). No assumed inverse operator.
    Partial atlas can omit feasible paths, never asserts non-reachability.
    """
    if (ledger.catalog is not c or ticket.catalog is not c or ticket.scope!=c.scope or goal not in c.positions
            or not _nonnegative(min_nominal) or min_nominal>1 or not _nonnegative(max_risk)
            or expert_id is not _GLOBAL and expert_id is not None and expert_id not in ticket.predictions):
        raise ValueError("invalid return scope or policy")
    initial=ReturnPath((),0.,0.,0,0)
    labels=defaultdict(list);labels[goal].append(initial)
    # Construct only within budget; partial reverse graph still yields valid paths.
    incoming=defaultdict(list);scans=0;bounded=False
    for k,p in c.proposals.items():
        if scans>=budget.max_potential_scans:bounded=True;break
        scans+=1;node,r=k;e=ledger.edge(*k)
        if e is not None:
            if e.status!="observed":continue
            edge=PlanEdge(node,r,e.destination,"observed",e.event_ids);risk=0.;unknown=0
        elif predictive and p.target is not None:
            _,pn=_prediction(ticket,k,expert_id)
            if pn is None or pn<min_nominal:continue
            edge=PlanEdge(node,r,p.target,"geometric_candidate",());risk=1-pn;unknown=1
        else:continue
        incoming[edge.destination].append((edge,float(c.costs[r]),risk,unknown,action_macs(c,r)))
    if not budget.max_generated:return ReturnAtlas(c.scope,ledger,ledger.version,goal,MappingProxyType({k:tuple(v) for k,v in labels.items()}),0,0,scans,True)
    serial=count();heap=[(0.,0.,0,next(serial),goal,initial)]
    exp=0;gen=1
    while heap:
        _,_,_,_,node,q=heappop(heap)
        if q not in labels[node] or len(q.edges)>=budget.max_steps:continue
        if exp>=budget.max_expansions:bounded=True;break
        exp+=1
        for edge,cost,risk,unknown,macs in incoming[node]:
            if gen>=budget.max_generated:bounded=True;break
            gen+=1
            v=ReturnPath((edge,)+q.edges,q.energy+cost,q.risk+risk,q.unknown+unknown,q.macs+macs)
            if (v.energy>budget.max_energy+1e-10 or v.risk>max_risk+1e-10 or v.unknown>budget.max_unknown
                    or v.macs>budget.max_integration_macs):continue
            bucket=labels[edge.source]
            if any(_dominates(a,v) for a in bucket):continue
            labels[edge.source]=[a for a in bucket if not _dominates(v,a)]+[v]
            heappush(heap,(v.risk,v.energy,len(v.edges),next(serial),edge.source,v))
        if gen>=budget.max_generated:break
    return ReturnAtlas(c.scope,ledger,ledger.version,goal,MappingProxyType({k:tuple(v) for k,v in labels.items()}),exp,gen,scans,bounded)


@dataclass(frozen=True)
class Tour:
    prefix: tuple
    source: str
    relation: str
    target: str
    blocked_return: ReturnPath
    nominal_return: ReturnPath
    reserve_energy: float
    reserve_steps: int
    reserve_macs: int
    risk: float
    information: float
    score: float
    version: int


@dataclass(frozen=True)
class TourSearch:
    tour: Tour | None
    expansions: int
    generated: int
    scans: int
    candidates: int
    rejected: int
    bounded: bool


def choose_tour(c,ledger,ticket,goal,budget,*,predictive=True,max_risk=.95,receipt_budget=8192,
                min_nominal=.45,redirect_margin=.08,expert_id=_GLOBAL):
    """At the anchor, rank one unknown action and reserve either return branch.

    Known prefix, one novel outward action; blocked and nominal outcomes get
    separately feasible return plans. Redirect outcome is NOT covered by
    these plans; use a conservative *heuristic* redirect score, not a law.
    Unknown return edges must have supported nominal estimates.
    """
    if (ledger.catalog is not c or ticket.catalog is not c or ticket.scope!=c.scope
            or not _int(receipt_budget) or not _nonnegative(redirect_margin) or redirect_margin>1):
        raise ValueError("invalid tour configuration")
    if min(budget.max_steps,budget.max_unknown,budget.max_expansions,budget.max_generated,receipt_budget)<1:
        return TourSearch(None,0,0,0,0,0,True)
    # Reserve part of each work budget for confirmed-prefix enumeration.
    rb=replace(budget,max_expansions=max(1,budget.max_expansions//2),
               max_generated=max(1,budget.max_generated//2))
    atlas=build_return_atlas(c,ledger,ticket,goal,rb,predictive=predictive,min_nominal=min_nominal,max_risk=max_risk,expert_id=expert_id)
    exp,gen,scans=atlas.expansions,atlas.generated,atlas.scans
    if gen>=budget.max_generated:return TourSearch(None,exp,gen,scans,0,0,True)
    serial=count();heap=[(0.,0,next(serial),goal,(),0)];gen+=1
    seen=defaultdict(list);seen[goal]=[(0,0.,0)]
    covered=Counter((k[1],v.cell) for k,v in ticket.values.items() if ledger.edge(*k) is not None)
    scale=max(1e-12,max((v.leverage for v in ticket.values.values()),default=1.))
    best=None;candidates=rejected=0;bounded=atlas.bounded
    while heap:
        energy,depth,_,node,prefix,prefix_macs=heappop(heap)
        if (depth,energy,prefix_macs) not in seen[node] or depth>=budget.max_steps:continue
        if exp>=budget.max_expansions:bounded=True;break
        exp+=1
        for r,cost in c.costs.items():
            if gen>=budget.max_generated:bounded=True;break
            gen+=1;k=node,r;e=ledger.edge(*k);ne=energy+cost;nd=depth+1;nm=prefix_macs+action_macs(c,r)
            if ne>budget.max_energy or nd>receipt_budget or nm>budget.max_integration_macs:continue
            if e is not None:
                if e.status!="observed" or nd>=budget.max_steps:continue
                bucket=seen[e.destination]
                if any(d<=nd and ec<=ne+1e-12 and m<=nm for d,ec,m in bucket):continue
                seen[e.destination]=[(d,ec,m) for d,ec,m in bucket if not(nd<=d and ne<=ec+1e-12 and nm<=m)]+[(nd,ne,nm)]
                pe=PlanEdge(node,r,e.destination,"observed",e.event_ids)
                heappush(heap,(ne,nd,next(serial),e.destination,prefix+(pe,),nm));continue
            v=ticket.values[k];target=c.proposals[k].target
            if target is None:rejected+=1;continue
            pa,pn=_prediction(ticket,k,expert_id)
            # P(redirect) = P(available)-P(nominal) only for coherent exact
            # probabilities. Independent heads are approximate; use margin
            # and pessimistic fallback, never advertise a confidence bound.
            hazard=min(1.,max(0.,pa-pn)+redirect_margin) if pa is not None and pn is not None else .30
            risk_left=max_risk-hazard
            if risk_left<0:rejected+=1;continue
            args=dict(steps=min(budget.max_steps,receipt_budget)-nd,energy=budget.max_energy-ne,
                      risk=risk_left,unknown=budget.max_unknown-1,macs=budget.max_integration_macs-nm)
            a=atlas.query(ledger,node,exclude=k,**args);b=atlas.query(ledger,target,**args)
            # If no independent support for the outgoing nominal, travel only
            # within the witnessed return basin. Hypothetical returns need p.
            if a is None or b is None or ((a.unknown or b.unknown) and pn is None):
                rejected+=1;continue
            risk=hazard+max(a.risk,b.risk)
            reserve_energy=ne+max(a.energy,b.energy);reserve_steps=nd+max(len(a.edges),len(b.edges))
            reserve_macs=nm+max(a.macs,b.macs)
            novelty=(v.leverage/scale)/math.sqrt(1+covered[r,v.cell])
            info=.60*novelty+.85*v.disagreement/math.log(2)+.25*v.entropy/math.log(2)
            score=info*(1/(1+risk))/(reserve_energy+.25)
            q=Tour(prefix,node,r,target,a,b,reserve_energy,reserve_steps,reserve_macs,risk,info,score,ledger.version)
            candidates+=1
            if best is None or (-q.score,q.risk,q.reserve_energy,q.source,q.relation)<(-best.score,best.risk,best.reserve_energy,best.source,best.relation):best=q
        if gen>=budget.max_generated:break
    return TourSearch(best,exp,gen,scans,candidates,rejected,bounded)


@dataclass(frozen=True)
class LocalContext:
    expert_id: str | None
    status: str
    rows: int
    cells: int
    compared: int


def local_context(ticket,ledger,*,min_rows=6,min_cells=3,margin=.04):
    """Select a temporary route hypothesis using only completed mission data.

    Never update the ticket, global tournament or model. Sparse/one-sided
    support preserves the global choice. With sufficient contradictory
    evidence, abstain; alternate needs independent paired improvement.
    This is within-world heuristic routing, not global expert promotion.
    """
    c=ticket.catalog
    if ledger.catalog is not c or ticket.scope!=c.scope or not _int(min_rows,1) or not _int(min_cells,2) or not _nonnegative(margin):
        raise ValueError("invalid local context scope")
    first={}
    for e in ledger.receipts:
        if e.kind=="traversal" and ledger.edge(e.source,e.relation).status!="conflict":
            first.setdefault((e.source,e.relation),e)
    strata=defaultdict(list);positive=0
    for k,e in first.items():
        target="nominal" if c.proposals[k].target is not None else "available"
        y=int(e.outcome=="traversed" and (target=="available" or e.destination==c.proposals[k].target))
        positive+=y;strata[k[1],ticket.values[k].cell].append((k,target,y))
    old=ticket.snapshot.expert_id;n=len(first);cells=len(strata)
    if n<min_rows or cells<min_cells or len({k[0] for k in strata})<2 or min(positive,n-positive)<2:
        return LocalContext(old,"insufficient_local_evidence",n,cells,0)
    scores={}
    for ident,table in ticket.predictions.items():
        excess=[];cover=[];good=0
        for rows in strata.values():
            delta=[];supported=0
            for k,target,y in rows:
                q=table[k][target];p=q.prior if q.probability is None else q.probability
                supported+=int(q.probability is not None);delta.append((p-y)**2-(q.prior-y)**2)
            v=float(np.mean(delta));excess.append(v);cover.append(supported/len(rows));good+=int(v<0)
        scores[ident]=(float(np.mean(excess)),float(np.mean(cover)),good)
    eligible={i:v[0] for i,v in scores.items() if v[0]<=-.02 and v[1]>=.60 and v[2]>=math.ceil(.60*cells)}
    if not eligible:return LocalContext(None,"local_abstain",n,cells,len(scores))
    top=min(eligible,key=lambda i:(eligible[i],i))
    if old in eligible and eligible[old]<=eligible[top]+margin:top=old
    return LocalContext(top,"local_retain" if top==old else "local_hypothesis",n,cells,len(scores))


class ReturnConstrainedSession(ExperienceSession):
    """After witnessed arrival, execute at most one outward probe per tour.

    Return first; no additional information-seeking until the actual anchor
    is reached. For unexpected outcomes repair from actual state, using a
    bounded recovery fallback if the return atlas cannot find a route.
    """
    def __init__(self,*args,predictive=True,max_tour_risk=.95,min_nominal=.45,local_arbitration=False,**kwargs):
        if not _nonnegative(max_tour_risk) or not _nonnegative(min_nominal) or min_nominal>1:
            raise ValueError("invalid return parameters")
        super().__init__(*args,**kwargs)
        self.predictive=bool(predictive);self.max_tour_risk=float(max_tour_risk);self.min_nominal=float(min_nominal)
        self.local_arbitration=bool(local_arbitration);self.route_expert=_GLOBAL;self.local_context_result=None
        self._tour=None;self._prefix=();self._returning=False;self._terminated=False;self._return_path=()
        self.tours=0;self.tours_returned=0;self.outward_probes=0;self.recovery_probes=0
        self.redirects=0;self.reserve_rejections=0;self.return_scans=0;self.return_replans=0
        self.return_fallbacks=0;self.max_reserved_energy=0.;self.max_reserved_steps=0;self.last_reserve=None

    def _remaining(self):
        b=self._budget()
        extra=len(self.history)-self.goal_attempts
        return replace(b,max_steps=max(0,min(b.max_steps,self.max_extra_attempts-extra,self.ledger.remaining)))

    def _charge_search(self,ex,gen,scans):
        self.expansions+=ex;self.generated+=gen;self.potential_scans+=scans
        self.experience_expansions+=ex;self.experience_generated+=gen;self.return_scans+=scans

    def _issue(self,node,r,target,kind,status):
        c=self.planner.catalog;b=self._remaining();m=action_macs(c,r)
        if node!=self.node or b.max_steps<1 or c.costs[r]>b.max_energy+1e-10 or m>b.max_integration_macs:
            return Decision("return_budget",None,None)
        e=self.ledger.edge(node,r)
        if (kind=="probe" and (e is not None or not self.allow_probe or b.max_unknown<1)
                or kind=="observed_step" and (e is None or e.status!="observed" or e.destination!=target)):
            return Decision("return_invalidated",None,None)
        self.integration_macs+=m
        q=ActionRequest(_hash(c.scope,self.initial_event,len(self.history),self.ledger.version,node,r),
                        c.scope,node,r,target,kind,self.ledger.version)
        self.pending=q
        return Decision(status,q,None)

    def _valid_path(self,path):
        node=self.node;c=self.planner.catalog;b=self._remaining()
        if (len(path)>b.max_steps or sum(c.costs[e.relation] for e in path)>b.max_energy+1e-10
                or sum(action_macs(c,e.relation) for e in path)>b.max_integration_macs):return False
        for e in path:
            if e.source!=node:return False
            ev=self.ledger.edge(node,e.relation)
            if ev is not None and (ev.status!="observed" or ev.destination!=e.destination):return False
            if ev is None and (e.evidence=="observed" or not self.allow_probe):return False
            node=e.destination
        return node==self.goal

    def _recover(self,b):
        c=self.planner.catalog
        if self.node==self.goal:
            self._returning=False;self._tour=None;self._prefix=();self._return_path=()
            self.tours_returned+=1
            return None
        if not self._return_path or not self._valid_path(self._return_path):
            self._return_path=();self.return_replans+=1
            atlas=build_return_atlas(c,self.ledger,self.ticket,self.goal,b,predictive=self.predictive,
                                     min_nominal=self.min_nominal,max_risk=self.max_tour_risk,expert_id=self.route_expert)
            self._charge_search(atlas.expansions,atlas.generated,atlas.scans)
            q=atlas.query(self.ledger,self.node,steps=b.max_steps,energy=b.max_energy,risk=self.max_tour_risk,
                          unknown=b.max_unknown,macs=b.max_integration_macs)
            if q is not None:self._return_path=q.edges
        if self._return_path:
            e=self._return_path[0];known=self.ledger.edge(e.source,e.relation)
            return self._issue(e.source,e.relation,e.destination,"probe" if known is None else "observed_step","return_requested")
        # A redirect or invalidated route can defeat reservation. Attempt
        # recovery using the remaining *same* quota, not an extra reset.
        self.return_fallbacks+=1
        b=self._remaining()
        if not b.max_steps or not b.max_generated or not b.max_expansions:return Decision("return_unresolved",None,None)
        # Restrict inherited mission planner to the remaining extra quota.
        old=self.budget;self.budget=replace(old,max_steps=b.max_steps,max_energy=b.max_energy)
        try:d=RecurrentSession.decide(self)
        finally:self.budget=old
        if d.request is None:return Decision("return_unresolved",None,d.plan)
        return Decision("emergency_return_requested",d.request,d.plan)

    def explore(self):
        if self.goal_attempts is None:raise ValueError("no observed goal arrival")
        if self.pending is not None:return Decision("awaiting_observation",self.pending,None)
        if self.conflict:return Decision("evidence_conflict",None,None)
        if not self.allow_probe:return Decision("acquisition_disabled",None,None)
        if self.local_arbitration and self.local_context_result is None:
            self.local_context_result=local_context(self.ticket,self.ledger)
            self.route_expert=self.local_context_result.expert_id
        b=self._remaining()
        if self._returning and self.node==self.goal:
            self._recover(b)
        if self._terminated or b.max_steps<=0 or b.max_energy<=0:
            return Decision("returned" if self.node==self.goal else "return_budget",None,None)
        if self._returning:
            d=self._recover(b)
            if d is not None:return d
        if self._tour is None:
            if self.node!=self.goal:return Decision("return_unresolved",None,None)
            found=choose_tour(self.planner.catalog,self.ledger,self.ticket,self.goal,b,
                              predictive=self.predictive,max_risk=self.max_tour_risk,
                              min_nominal=self.min_nominal,receipt_budget=self.ledger.remaining,expert_id=self.route_expert)
            self._charge_search(found.expansions,found.generated,found.scans)
            self.frontier_scores+=found.candidates;self.reserve_rejections+=found.rejected
            self.coverage_checks+=len(self.ticket.values)
            if found.tour is None:self._terminated=True;return Decision("no_returnable_frontier",None,None)
            self._tour=found.tour;self._prefix=found.tour.prefix
            self.tours+=1;self.max_reserved_energy=max(self.max_reserved_energy,self._tour.reserve_energy)
            self.max_reserved_steps=max(self.max_reserved_steps,self._tour.reserve_steps)
            self.last_reserve=self._tour;self.choices.append(self._tour)
        q=self._tour
        # Before every outward movement recheck the remainder and both
        # branch reservations against the current actual evidence/budgets.
        c=self.planner.catalog;b=self._remaining()
        prefix_energy=sum(c.costs[e.relation] for e in self._prefix)
        reserve_steps=len(self._prefix)+1+max(len(q.blocked_return.edges),len(q.nominal_return.edges))
        reserve_energy=prefix_energy+c.costs[q.relation]+max(q.blocked_return.energy,q.nominal_return.energy)
        reserve_macs=sum(action_macs(c,e.relation) for e in self._prefix)+action_macs(c,q.relation)+max(q.blocked_return.macs,q.nominal_return.macs)
        if (reserve_steps>b.max_steps or reserve_energy>b.max_energy+1e-10 or reserve_macs>b.max_integration_macs
                or self.ledger.edge(q.source,q.relation) is not None):
            self._returning=True;self._return_path=();return self._recover(b) or Decision("return_invalidated",None,None)
        if self._prefix:
            e=self._prefix[0]
            return self._issue(e.source,e.relation,e.destination,"observed_step","outward_prefix_requested")
        return self._issue(q.source,q.relation,q.target,"probe","outward_probe_requested")

    def accept(self,feedback):
        returning=self._returning;q=self._tour;prefix=self._prefix
        result=RecurrentSession.accept(self,feedback)
        if self.goal_attempts is None:return result
        if returning:
            if result.request.kind=="probe":self.recovery_probes+=1
            if self._return_path and result.actual==self._return_path[0].destination and result.outcome=="traversed":
                self._return_path=self._return_path[1:]
            else:self._return_path=()
        elif q is not None:
            if prefix:
                if result.actual==prefix[0].destination and result.outcome=="traversed":self._prefix=prefix[1:]
                else:self._returning=True;self._return_path=()
            else:
                self.outward_probes+=1;self._returning=True
                if result.outcome=="blocked":self._return_path=q.blocked_return.edges
                elif result.actual==q.target:self._return_path=q.nominal_return.edges
                else:self.redirects+=1;self._return_path=()
        # Latch actual returns even when the last action exhausts the quota.
        if self._returning and self.node==self.goal and not self.conflict:self._recover(self._remaining())
        return result
