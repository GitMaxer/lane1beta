"""RFC11: bounded event-triggered expensive epistemic alternatives.

Only local outgoing geometric/observed candidates, frozen ticket evidence
and already accepted receipts enter the trigger. It is a cheap proxy, not
a reachability or information-gain certificate. A rejected event executes
exactly the ordinary one-candidate planner (no speculative search).
"""
from collections import Counter
from hashlib import sha256
import math
import numpy as np
from mission_foraging import MissionForagingPlanner, _key
from experience_acquisition import TicketRiskPlanner
from recurrent_planning import _int, _nonnegative, SearchBudget


class EventTriggeredPlanner(MissionForagingPlanner):
    def __init__(self,catalog,ticket,snapshot,*,policy="event",max_events=2,
                 min_gap=.12,min_value=.45,period=12,**kwargs):
        super().__init__(catalog,ticket,snapshot,**kwargs)
        if (policy not in ("event","periodic") or not _int(max_events) or not _int(period,1)
                or not all(_nonnegative(x) for x in (min_gap,min_value))):
            raise ValueError("invalid event arbitration")
        self.policy=policy;self.max_events=max_events;self.min_gap=min_gap
        self.min_value=min_value;self.period=period
        # Stable opaque-scope staggering, not a phase or outcome signal.
        self.period_offset=int(sha256(ticket.scope.encode()).hexdigest()[:8],16)%period
        self.gate_calls=0;self.events=0;self.gate_edges=0;self.gate_dimensions=0
        self.gate_receipt_scans=0;self._last_event_version=None
        self.event_reasons=Counter();self.event_switches=0
        self.event_expansions=0;self.event_macs=0

    def _local_value(self,ledger,e):
        if e.evidence=="observed":return 0.
        k=e.source,e.relation;key=_key(self.ticket,k);v=self.ticket.values[k]
        return self.snapshot.deficit(key)/math.sqrt(1+self._visited.get(key,0))*(1+v.entropy+v.disagreement+min(1.,v.leverage))

    def _event(self,ledger,start,goal,budget):
        self.gate_calls+=1
        if self.events>=self.max_events:return "event_budget"
        if not self.forage or self.switches>=self.max_switches:return "disabled_or_switch_budget"
        if self._last_event_version==ledger.version:return "same_version"
        if start==goal or budget.max_steps<2 or budget.max_unknown==0:return "no_room"
        if not budget.max_expansions or not budget.max_generated or budget.max_energy<=0:return "no_room"
        if self.monitor.update(ledger):return "suspended"
        # Bounded by relation count, and only real-ledger or geometric arcs.
        self.gate_edges+=len(self.catalog.costs)
        edges=[e for e in self._edges(ledger,start,True) if self.catalog.costs[e.relation]<=budget.max_energy]
        if len(edges)<2:return "single_local_option"
        if any(e.evidence=="observed" and e.destination==goal for e in edges):return "observed_goal"
        if not any(e.evidence!="observed" for e in edges):return "no_novel_option"
        if self.policy=="periodic":
            return "trigger" if (self.gate_calls-1+self.period_offset)%self.period==0 else "periodic_wait"
        before=self.coverage_checks;self._refresh(ledger)
        self.gate_receipt_scans+=self.coverage_checks-before
        # A local task proxy (not an admissible heuristic). Count coordinate
        # work separately from exact route integration MACs.
        g=self.catalog.anchor(goal);width=len(g);rows=[]
        for e in edges:
            k=e.source,e.relation;observed=e.evidence=="observed"
            failure=0. if observed else self.snapshot.failure(self.ticket,k,calibrate=self.calibrate)[0]
            d=float(np.linalg.norm(self.catalog.anchor(e.destination)-g))/math.sqrt(width)
            self.gate_dimensions+=width
            cost=self.catalog.costs[e.relation]+(0. if observed else .75+2*failure)+d
            rows.append((e,self._local_value(ledger,e),failure,cost))
        task=min(rows,key=lambda x:(x[3],x[0].relation))
        eligible=[x for x in rows if x[2]<=task[2]+self.risk_slack+1e-12
                  and x[0].evidence!="observed"]
        if not eligible:return "risk"
        info=max(eligible,key=lambda x:(x[1],-x[3],x[0].relation))
        # If both proxies already agree, the costly alternative search has
        # no local justification. A disagreement must clear an absolute and
        # relative value floor; full RFC10 arbitration still decides.
        if info[0].relation==task[0].relation:return "aligned"
        if info[1]<self.min_value or info[1]-task[1]<self.min_gap:return "low_value"
        return "trigger"

    def search(self,ledger,start,goal,*,alternatives=2,allow_unknown=True,**kwargs):
        if alternatives!=1 or not allow_unknown:
            return TicketRiskPlanner.search(self,ledger,start,goal,alternatives=alternatives,
                                            allow_unknown=allow_unknown,**kwargs)
        self._check(ledger)
        if start not in self.catalog.positions or goal not in self.catalog.positions:
            raise ValueError("invalid search endpoints")
        why=self._event(ledger,start,goal,kwargs.get("budget",SearchBudget()))
        self.event_reasons[why]+=1
        if why!="trigger":
            return TicketRiskPlanner.search(self,ledger,start,goal,alternatives=1,allow_unknown=True,**kwargs)
        self.events+=1;self._last_event_version=ledger.version
        before=self.switches
        r=super().search(ledger,start,goal,alternatives=1,allow_unknown=True,**kwargs)
        self.event_switches+=self.switches-before
        self.event_expansions+=r.expansions;self.event_macs+=r.integration_macs
        return r


class DeferredEventPlanner(EventTriggeredPlanner):
    """Baseline-first gated secondary search, charged against remaining budget.

    The first actual route hypothesis is a stronger comparison than a local
    goal-distance proxy. No unrequested secondary search, no replacement of
    a baseline by a partial integration, and no free repeated expansions.
    """
    def __init__(self,*args,min_gap=.05,**kwargs):
        super().__init__(*args,min_gap=min_gap,**kwargs)

    def _after_baseline(self,ledger,start,goal,remaining,base):
        self.gate_calls+=1
        if self.events>=self.max_events:return "event_budget"
        if not self.forage or self.switches>=self.max_switches:return "disabled_or_switch_budget"
        if self._last_event_version==ledger.version:return "same_version"
        if (not base.hypotheses or base.bounded or remaining.max_steps<2 or not remaining.max_unknown
                or not remaining.max_expansions or not remaining.max_generated or not remaining.max_integration_macs
                or remaining.max_energy<=0):return "no_room"
        if self.monitor.update(ledger):return "suspended"
        a=base.hypotheses[0]
        if not a.edges:return "no_room"
        first=a.edges[0]
        if first.evidence=="observed" and first.destination==goal:return "observed_goal"
        self.gate_edges+=len(self.catalog.costs)
        others=[e for e in self._edges(ledger,start,True) if e.relation!=first.relation
                and e.evidence!="observed" and self.catalog.costs[e.relation]<=remaining.max_energy]
        if not others:return "no_novel_option"
        before=self.coverage_checks;self._refresh(ledger);self.gate_receipt_scans+=self.coverage_checks-before
        ref=self._local_value(ledger,first)
        risk=0. if first.evidence=="observed" else self.snapshot.failure(self.ticket,(first.source,first.relation),calibrate=self.calibrate)[0]
        viable=[e for e in others if self.snapshot.failure(self.ticket,(e.source,e.relation),calibrate=self.calibrate)[0]<=risk+self.risk_slack]
        if not viable:return "risk"
        val=max(self._local_value(ledger,e) for e in viable)
        if val<self.min_value or val-ref<=self.min_gap:return "low_value"
        return "trigger"

    def search(self,ledger,start,goal,*,alternatives=2,allow_unknown=True,**kwargs):
        from dataclasses import replace
        if alternatives!=1 or not allow_unknown:
            return TicketRiskPlanner.search(self,ledger,start,goal,alternatives=alternatives,
                                            allow_unknown=allow_unknown,**kwargs)
        budget=kwargs.pop("budget",SearchBudget())
        base=TicketRiskPlanner.search(self,ledger,start,goal,alternatives=1,allow_unknown=True,budget=budget,**kwargs)
        remaining=replace(budget,max_expansions=max(0,budget.max_expansions-base.expansions),
                          max_generated=max(0,budget.max_generated-base.generated),
                          max_potential_scans=max(0,budget.max_potential_scans-base.potential_scans),
                          max_integration_macs=max(0,budget.max_integration_macs-base.integration_macs))
        why=self._after_baseline(ledger,start,goal,remaining,base);self.event_reasons[why]+=1
        if why!="trigger":return base
        self.events+=1;self._last_event_version=ledger.version
        more=TicketRiskPlanner.search(self,ledger,start,goal,alternatives=2,allow_unknown=True,budget=remaining,**kwargs)
        self.event_expansions+=more.expansions;self.event_macs+=more.integration_macs
        a=base.hypotheses[0];selected=None
        if len(more.hypotheses)>=2:self.opportunities+=1
        for b in more.hypotheses:
            if not b.edges or b.edges[0].relation==a.edges[0].relation or b.integration.prefix!=len(b.edges):continue
            extra=max(0.,b.energy-a.energy)
            if (self.planned_extra+extra>self.extra_energy+1e-10 or b.cost>a.cost+.75+1e-10
                    or b.unknown>a.unknown+1):continue
            if self.ticket.snapshot.expert_id is None and extra>1e-10:continue
            if self._path_risk(b)>self._path_risk(a)+self.risk_slack:
                self.risk_rejections+=1;continue
            self.scored+=2
            if self._value(ledger,b)<=self._value(ledger,a)+self.min_gain:continue
            selected=b;self.switches+=1;self.event_switches+=1;self.planned_extra+=extra;break
        return replace(base,hypotheses=(selected,a) if selected is not None else base.hypotheses,
                       expansions=base.expansions+more.expansions,generated=base.generated+more.generated,
                       potential_scans=base.potential_scans+more.potential_scans,
                       integration_macs=base.integration_macs+more.integration_macs,
                       potential_cache_hit=base.potential_cache_hit or more.potential_cache_hit,
                       bounded=base.bounded or more.bounded,frontier_peak=max(base.frontier_peak,more.frontier_peak))
