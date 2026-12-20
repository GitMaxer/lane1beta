"""I-19 opt-in LSC + supervised REC + fixed-head FF-share functional review.
Trusted exclusive experiment driver; no SEM topology or autonomous REC action
settlement. Caller owns real clock, disjoint validation and full-state rollback.
"""
from dataclasses import dataclass
from collections import OrderedDict
import hashlib
import math
from typing import Callable, Optional
import torch
from .local_credit import LocalCredit
from .transactional_credit import _integer, _native_stamp
from .metabolic import replay_allowed

@dataclass(frozen=True)
class Outcome:
    episode: int
    tick: int
    action: int
    target: int
    reward: float
    loss: float


@dataclass(frozen=True)
class FunctionalEvaluation:
    """One fixed validation set with explicit mesh-decision availability.

    An eventless presentation has no usable decoder decision and therefore
    must carry ``None`` rather than a numeric loss derived from zero logits.
    """

    losses: tuple[Optional[float], ...]
    mesh_events: tuple[bool, ...]


def _validate_functional_evaluation(value, expected: int) -> FunctionalEvaluation:
    if not isinstance(value, FunctionalEvaluation):
        raise TypeError("evaluate must return FunctionalEvaluation with mesh event status")
    if len(value.losses) != expected or len(value.mesh_events) != expected:
        raise ValueError("functional evaluation must cover the fixed validation set")
    for loss, event in zip(value.losses, value.mesh_events):
        if not isinstance(event, bool):
            raise ValueError("mesh event availability must be boolean")
        if event:
            if loss is None or not math.isfinite(float(loss)) or float(loss) < 0.0:
                raise ValueError("eventful validation rows require a finite nonnegative NLL")
        elif loss is not None:
            raise ValueError("eventless validation rows must not carry a numeric NLL")
    return value


def physical_binding(credit):
    """Weights, mask and topology; tags may age and are rechecked at capture."""
    h=hashlib.sha256(repr((credit.epochs,_native_stamp(credit.synapses))).encode())
    for s in credit.synapses:
        h.update(repr((s._slow_weight_bounds(),s._fast_weight_bounds())).encode())
        for name in ('w_fast','w_slow','mask'):
            x=getattr(s,name).detach().cpu().contiguous()
            h.update(repr((name,str(x.dtype),tuple(x.shape))).encode())
            h.update(x.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def ablate_share(credit, episode):
    """Intervention ONLY inside caller-owned full-state rollback scope."""
    plan=[]
    for (z,r,p),shares in credit.ledger.claims.items():
        if episode not in shares:continue
        s=credit.synapses[z];f=float(s.w_fast[r,p]);v=shares[episode]
        if f!=credit.ledger.expected[(z,r,p)] or not bool(s.mask[r,p]) or f*v<=0 or abs(v)>abs(f)+1e-12:
            raise ValueError('stale or invalid share')
        plan.append((s,r,p,f-v))
    for s,r,p,v in plan:s.w_fast[r,p]=v
    return len(plan)


class UnifiedCredit:
    """One proposal per review; bounded virtual ticks, not full compute/ATP cost.
    Score is conditional necessity of a tracked FF share in a fixed learned
    model, not causal decomposition of the episode's entire utility.
    """
    def __init__(self,credit,classes,*,operator_binding: Callable[[], str],min_gain=.002,min_wins=3,max_candidates=4,virtual_budget=1440,factor=.5):
        if not isinstance(credit,LocalCredit):raise TypeError('LocalCredit required')
        if not callable(operator_binding):
            raise TypeError('operator_binding callback required for functional proposals')
        self.credit=credit;self.classes=_integer(classes,2)
        self.min_wins=_integer(min_wins,1);self.max_candidates=_integer(max_candidates,1)
        self.budget=_integer(virtual_budget,1)
        if not math.isfinite(min_gain) or min_gain<=0 or not math.isfinite(factor) or not 0<factor<=1:raise ValueError('invalid review policy')
        self.min_gain=min_gain;self.factor=factor;self.outcomes=OrderedDict();self.cues={}
        self.operator_binding = operator_binding
        self.pending=None;self.proposal=None;self.last_review=-1;self.last_sleep_tick=-1
        self.spent=0;self.review_count=0;self.sleep_checks=0;self.last_confirmed=-1

    def _operator_fingerprint(self):
        value = self.operator_binding()
        if not isinstance(value, str) or not value:
            raise ValueError('operator_binding must return a nonempty stable fingerprint')
        return value

    def _functional_binding(self):
        return physical_binding(self.credit), self._operator_fingerprint()

    def begin(self,episode,tick):
        if self.pending is not None or self.proposal is not None:raise RuntimeError('busy controller')
        token=self.credit.begin(episode,tick,self.credit.epochs)
        self.pending=(token,episode,tick,None,None);return token

    def predict(self,token,tick,logits):
        p=self.pending
        if p is None or token is not p[0] or p[3] is not None or _integer(tick)<=p[2]:raise ValueError('invalid prediction')
        scores=torch.as_tensor(logits).detach().double().cpu().clone()
        if scores.shape!=(self.classes,) or not torch.isfinite(scores).all():raise ValueError('invalid logits')
        self.pending=(*p[:3],tick,scores.log_softmax(0))
        return int(scores.argmax())

    def confirm(self,token,tick,target,cues):
        p=self.pending
        if p is None or token is not p[0] or p[3] is None or _integer(tick)<p[3] or not 0<=_integer(target)<self.classes:raise ValueError('invalid outcome')
        if len(cues)!=len(self.credit.synapses):raise ValueError('invalid cues')
        cs=[]
        for s,c in zip(self.credit.synapses,cues):
            x=torch.as_tensor(c).detach().clone()
            if x.shape!=(s.n_pre,) or not torch.isfinite(x).all():raise ValueError('invalid cue')
            cs.append(x)
        action=int(p[4].argmax());loss=float(-p[4][target])
        r=self.credit.commit(token,tick,loss,self.credit.epochs)
        receipt=Outcome(p[1],tick,action,target,1. if action==target else -1.,loss)
        self.outcomes[p[1]]=receipt;self.cues[p[1]]=tuple(cs);self.pending=None;self.last_confirmed=p[1]
        self._prune();return receipt,r

    def abort(self,token,tick):
        if self.pending is None or token is not self.pending[0]:raise ValueError('wrong token')
        self.credit.abort(token,tick,self.credit.epochs);self.pending=None;self._prune()

    def _prune(self):
        for e in list(self.outcomes):
            if e not in self.credit.ledger.receipts:del self.outcomes[e];del self.cues[e]

    def review(self,tick,validation_n,ticks_per_example,evaluate):
        """Review fixed validation rows with event-gated, operator-bound NLL.

        ``evaluate(episode|None)`` returns ``FunctionalEvaluation`` in the same
        validation order for every call. Charge full cost before each
        evaluation, including failure. Caller restores the host after each
        trial; both native FF and caller-supplied operator bindings are checked.
        """
        self.credit._guard(tick,self.credit.epochs)
        if self.pending is not None or self.proposal is not None:raise RuntimeError('busy controller')
        if self.last_confirmed<=self.last_review:raise ValueError('no new confirmed experience')
        n=_integer(validation_n,2);cost=n*_integer(ticks_per_example,1)
        self.credit.ledger.advance(tick);self._prune();self.last_review=self.last_confirmed
        available=sorted((e for e in self.outcomes if self.credit.ledger.mass(e)>0),
                         key=lambda e:(-self.credit.ledger.mass(e),e))
        candidates=available[:self.max_candidates]
        binding=self._functional_binding();self.review_count+=1
        def run(e):
            self.spent+=cost
            try:a=_validate_functional_evaluation(evaluate(e),n)
            finally:
                if self._functional_binding()!=binding:
                    raise RuntimeError('virtual evaluation did not restore FF/operator state')
            return a
        records=[];base=None;status='reviewed'
        if candidates and self.spent+2*cost<=self.budget:
            base=run(None)
            if not all(base.mesh_events):
                status='baseline_mesh_event_unavailable'
                return dict(status=status,candidates=[],selected=None,baseline_nll=None,
                            baseline_eventful_rows=sum(base.mesh_events),validation_rows=n,
                            tracked_episodes=len(self.outcomes),available_episodes=len(available),
                            shortlisted_candidates=len(candidates),evaluated_candidates=0,
                            omitted_candidates=len(available),unreviewed=len(available),
                            unreviewed_shortlisted=len(candidates),virtual_ticks=self.spent)
            for e in candidates:
                if self.spent+cost>self.budget:break
                a=run(e)
                eventful_rows=sum(a.mesh_events)
                if eventful_rows != n:
                    records.append(dict(episode=e,gain=None,wins=0,mass=self.credit.ledger.mass(e),
                                        reward=self.outcomes[e].reward,eligible=False,
                                        status='mesh_event_unavailable',
                                        eventful_rows=eventful_rows,validation_rows=n))
                    continue
                delta=[float(x)-float(y) for x,y in zip(a.losses,base.losses)]
                gain=math.fsum(delta)/n;wins=sum(d>1e-6 for d in delta)
                records.append(dict(episode=e,gain=gain,wins=wins,mass=self.credit.ledger.mass(e),
                                    reward=self.outcomes[e].reward,eligible=gain>=self.min_gain and wins>=self.min_wins,
                                    status='evaluated',eventful_rows=eventful_rows,validation_rows=n))
        eligible=[r for r in records if r['eligible']]
        if eligible:
            best=max(eligible,key=lambda r:(r['gain'],-r['episode']))
            e=best['episode'];self.proposal=(e,binding,tick,self._shares(e))
        evaluated=len(records)
        omitted=max(0,len(available)-evaluated)
        if candidates and base is None and self.spent+2*cost>self.budget:
            status='budget_exhausted'
        elif candidates and len(records)<len(candidates):
            status='budget_exhausted'
        return dict(status=status,candidates=records,
                    selected=None if self.proposal is None else self.proposal[0],
                    baseline_nll=None if base is None else math.fsum(float(x) for x in base.losses)/n,
                    baseline_eventful_rows=None if base is None else sum(base.mesh_events),
                    tracked_episodes=len(self.outcomes),available_episodes=len(available),
                    shortlisted_candidates=len(candidates),evaluated_candidates=evaluated,
                    omitted_candidates=omitted,unreviewed=omitted,
                    unreviewed_shortlisted=max(0,len(candidates)-evaluated),
                    virtual_ticks=self.spent)

    def _shares(self,e):
        return tuple(sorted((k,v[e]) for k,v in self.credit.ledger.claims.items() if e in v))

    def cancel_proposal(self):
        """Explicit discard; new confirmed experience needed for another review."""
        if self.pending is not None:raise RuntimeError("pending experience")
        old=self.proposal;self.proposal=None
        return old is not None

    def sleep_tick(self,tick,phase,release,effective_load):
        """Call after actual committed host tick; native capture disabled."""
        self.credit._guard(tick,self.credit.epochs,check_native=False)
        if tick<=self.last_sleep_tick:raise ValueError('duplicate sleep tick')
        self.last_sleep_tick=tick;self.sleep_checks+=1
        if self.proposal is None:return None
        e,binding,review_tick,shares=self.proposal
        if tick<=review_tick:raise ValueError('capture must follow review')
        if e not in self.credit.ledger.receipts or tick-self.credit.ledger.receipts[e].tick>self.credit.ledger.ttl:
            self.proposal=None;return dict(status='expired',episode=e,tick=tick)
        if not replay_allowed('calcium',phase,release,effective_load):return None
        self.proposal=None
        if physical_binding(self.credit)!=binding[0] or self._shares(e)!=shares:
            return dict(status='stale_binding',episode=e,tick=tick)
        if self._operator_fingerprint()!=binding[1]:
            return dict(status='stale_functional_binding',episode=e,tick=tick)
        r=self.credit.capture(self.credit.last_capture+1,e,tick,self.credit.epochs,self.cues[e],self.factor)
        return dict(status='captured' if r['transfers'] else 'no_transfer',episode=e,tick=tick,**r)
