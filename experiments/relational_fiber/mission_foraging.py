"""RFC-10: bounded mission-integrated acquisition and persistent context retention.

No counterfactual action becomes a receipt. Calibration is prequential and
world-balanced; it is a descriptive heuristic, not a safety certificate.
No task/regime IDs or hidden-world labels are used.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from types import MappingProxyType
import math
from context_memory import BalancedContextLearner
from experience_acquisition import TicketRiskPlanner
from recurrent_planning import _int, _nonnegative


class PersistentContextLearner(BalancedContextLearner):
    """Keep up to K-2 consolidated nonseed contexts and one probation slot.

    Retention is not activation: RFC09 fresh balanced tournament, drift
    suspension, and chronological fit/select/calibrate are unchanged.
    Persistent means across worlds within this bounded learner, not disk IO.
    """
    def __init__(self,*args,consolidate_after=3,**kwargs):
        super().__init__(*args,**kwargs)
        if not _int(consolidate_after,1):raise ValueError("invalid consolidation threshold")
        self.consolidate_after=consolidate_after
        self.evictions=0;self.verified_evictions=0;self.protected_saves=0

    @property
    def protected(self):
        stable=[i for i in self.contexts if i!=self.seed and self.contexts[i].updates>=self.consolidate_after]
        stable.sort(key=lambda i:(-self.contexts[i].updates,-len(self.contexts[i].counts),-self.last_used[i],i))
        return frozenset(stable[:max(0,self.max_experts-2)])

    def _eviction_candidate(self,candidates):
        base=super()._eviction_candidate(candidates)
        free=set(candidates)-self.protected
        # A probationary slot is guaranteed at suspended-agent admission.
        # Fail explicitly if a caller violates the admission contract.
        if not free:raise ValueError("no probationary slot")
        evict=min(free,key=lambda i:(self.last_used[i],i))
        self.evictions+=1
        self.verified_evictions+=int(self.contexts[evict].updates>=self.consolidate_after)
        self.protected_saves+=int(base!=evict)
        return evict


def _key(ticket,k):
    return k[1],ticket.values[k].cell


def _prob(ticket,k):
    ident=ticket.snapshot.expert_id;target="nominal" if ticket.catalog.proposals[k].target is not None else "available"
    if ident is not None:
        q=ticket.predictions[ident][k][target]
        if q.probability is not None:return float(q.probability),True
    return float(ticket.priors.get((k[1],target),.5)),False


def _bin(ticket,k,p,supported):
    target="nominal" if ticket.catalog.proposals[k].target is not None else "available"
    return k[1],target,min(3,int(p*4)),supported


@dataclass(frozen=True)
class RiskSnapshot:
    scope: str
    revision: int
    coverage: object
    residuals: object
    return_worlds: int
    nonreturn_rate: float

    def deficit(self,key):
        return 1/math.sqrt(1+self.coverage.get(key,0))

    def failure(self,ticket,k,*,calibrate=True):
        if ticket.scope!=self.scope or ticket.snapshot.revision!=self.revision:raise ValueError("stale risk snapshot")
        p,supported=_prob(ticket,k)
        # World-balanced residual shrinkage, not independent observations.
        n,residual=self.residuals.get(_bin(ticket,k,p,supported),(0,0.))
        if not calibrate or n<4:return 1-p,False
        return min(1.,max(0.,1-p+n/(n+8)*residual)),True

    def return_cap(self,maximum=.95,target=.15):
        if not all(_nonnegative(x) and x<=1 for x in (maximum,target)):
            raise ValueError("invalid return threshold")
        excess=max(0.,self.nonreturn_rate-target) if self.return_worlds>=4 else 0.
        return max(.40*maximum,maximum-1.5*excess)


class OutcomeMemory:
    """Bounded rolling world groups. One distinct traversal per key/world.
    Fit residual p-y for *failure*, not imagined full-path success.
    Return calibration controls an optional episode-level risk threshold
    from actual explored-and-returned episodes; it is not tour probability.
    """
    def __init__(self,*,history=48,max_worlds=4096,max_receipts=8192):
        if not all(_int(x,1) for x in (history,max_worlds,max_receipts)):raise ValueError("invalid outcome budget")
        self.batches=deque(maxlen=history);self.worlds=set();self.max_worlds=max_worlds
        self.max_receipts=max_receipts;self.pending=None

    def begin(self,ticket,ledger):
        c=ticket.catalog
        if (self.pending is not None or ledger.catalog is not c or ledger.receipts
                or c.world in self.worlds or len(self.worlds)>=self.max_worlds):
            raise ValueError("fresh outcome world required")
        coverage=defaultdict(int);res=defaultdict(list);returns=[]
        for cells,loss,outcome in self.batches:
            for k in cells:coverage[k]+=1
            for k,v in loss.items():res[k].append(v)
            if outcome is not None:returns.append(outcome)
        snap=RiskSnapshot(ticket.scope,ticket.snapshot.revision,MappingProxyType(dict(coverage)),
                          MappingProxyType({k:(len(v),sum(v)/len(v)) for k,v in res.items()}),
                          len(returns),sum(returns)/len(returns) if returns else 0.)
        self.pending=(ticket,ledger,snap)
        return snap

    def finish(self,session):
        if self.pending is None:raise ValueError("no pending outcome world")
        t,l,s=self.pending
        if (session.ledger is not l or session.ticket is not t or session.pending is not None
                or len(l.receipts)>self.max_receipts):
            raise ValueError("outcome scope or incomplete feedback")
        # Only feedback actually accepted by this session may update outcome
        # memory. Independently inserted traversal receipts are not credited.
        actual={r.observation_event:(r.request.request_id,r.request.source,r.request.relation,r.actual,r.outcome)
                for r in session.history}
        traversals=[e for e in l.receipts if e.kind=="traversal"]
        if (len(traversals)!=len(actual) or any(actual.get(e.event_id)!=(e.request_id,e.source,e.relation,e.destination,e.outcome)
                                               for e in traversals)):
            raise ValueError("outcome receipts do not match accepted feedback")
        groups=defaultdict(list);cells=set();seen=set();raw=corrected=0.;n=0;calibrated=0
        for e in l.receipts:
            k=e.source,e.relation
            if e.kind!="traversal" or k in seen or l.edge(*k).status=="conflict":continue
            seen.add(k);cells.add(_key(t,k))
            p,supported=_prob(t,k)
            success=e.outcome=="traversed" and (t.catalog.proposals[k].target is None or e.destination==t.catalog.proposals[k].target)
            failure=1-int(success);q,used=s.failure(t,k)
            groups[_bin(t,k,p,supported)].append(failure-(1-p))
            raw+=(1-p-failure)**2;corrected+=(q-failure)**2;n+=1;calibrated+=int(used)
        # An actually completed acquisition attempt, after observed mission
        # arrival. No count for a hypothetical tour or no exploration.
        explored=session.goal_attempts is not None and len(session.history)>session.goal_attempts
        outcome=int(session.node!=session.goal) if explored else None
        self.batches.append((frozenset(cells),{k:sum(v)/len(v) for k,v in groups.items()},outcome))
        self.worlds.add(t.catalog.world);self.pending=None
        return dict(risk_rows=n,risk_raw=raw,risk_corrected=corrected,risk_calibrated=calibrated)


class MissionForagingPlanner(TicketRiskPlanner):
    """Arbitrate among goal-directed alternatives, not disconnected probes.

    Both treatment and route-only control enumerate exactly the same number
    of alternatives. Select only geometrically integrated paths within a
    bounded relative energy/cost/unknown budget; actual traversal still
    requires the existing RFC05 request/feedback handshake.
    """
    def __init__(self,catalog,ticket,snapshot,*,forage=True,calibrate=True,
                 extra_energy=1.,max_switches=4,min_gain=.05,risk_slack=.10):
        super().__init__(catalog,ticket)
        if (snapshot.scope!=ticket.scope or snapshot.revision!=ticket.snapshot.revision
                or not _int(max_switches) or not all(_nonnegative(x) for x in (extra_energy,min_gain,risk_slack))):
            raise ValueError("invalid mission foraging parameters")
        self.ticket=ticket;self.snapshot=snapshot;self.forage=bool(forage);self.calibrate=bool(calibrate)
        self.extra_energy=extra_energy;self.max_switches=max_switches;self.min_gain=min_gain;self.risk_slack=risk_slack
        self.switches=0;self.planned_extra=0.;self.opportunities=0;self.scored=0;self.risk_rejections=0
        self.coverage_checks=0;self._ledger_version=None;self._visited={}

    def _refresh(self,ledger):
        if ledger.version!=self._ledger_version:
            counts=defaultdict(int);seen=set()
            for e in ledger.receipts:
                k=e.source,e.relation
                if e.kind=="traversal" and k not in seen:
                    seen.add(k);counts[_key(self.ticket,k)]+=1
                self.coverage_checks+=1
            self._visited=counts;self._ledger_version=ledger.version

    def _value(self,ledger,path):
        e=path.edges[0];k=e.source,e.relation
        if ledger.edge(*k) is not None:return 0.
        key=_key(self.ticket,k);v=self.ticket.values[k]
        deficit=self.snapshot.deficit(key)/math.sqrt(1+self._visited.get(key,0))
        return deficit*(1+v.entropy+v.disagreement+min(1.,v.leverage))

    def _path_risk(self,path):
        # Sum of marginal failure scores as a relative cost, NOT a path
        # failure probability, and no independence assumption.
        return sum(self.snapshot.failure(self.ticket,(e.source,e.relation),calibrate=self.calibrate)[0]
                   for e in path.edges if e.evidence!="observed")

    def search(self,ledger,start,goal,*,alternatives=2,allow_unknown=True,**kwargs):
        if alternatives!=1 or not allow_unknown:
            return super().search(ledger,start,goal,alternatives=alternatives,allow_unknown=allow_unknown,**kwargs)
        result=super().search(ledger,start,goal,alternatives=2,allow_unknown=allow_unknown,**kwargs)
        if len(result.hypotheses)<2:return result
        self.opportunities+=1
        if not self.forage or self.switches>=self.max_switches:return result
        self._refresh(ledger)
        a,b=result.hypotheses[:2]
        if b.integration.prefix!=len(b.edges) or not b.edges:return result
        extra=max(0.,b.energy-a.energy)
        if (self.planned_extra+extra>self.extra_energy+1e-10 or b.cost>a.cost+.75+1e-10
                or b.unknown>a.unknown+1):return result
        # In abstention do not plan additional energy on predictive grounds.
        if self.monitor.update(ledger):return result
        if self.ticket.snapshot.expert_id is None and extra>1e-10:return result
        if self._path_risk(b)>self._path_risk(a)+self.risk_slack:
            self.risk_rejections+=1;return result
        self.scored+=2
        if self._value(ledger,b)<=self._value(ledger,a)+self.min_gain:return result
        self.switches+=1;self.planned_extra+=extra
        return replace(result,hypotheses=(b,a)+result.hypotheses[2:])
