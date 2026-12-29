"""RFC-07: bounded world-prequential affordance plasticity.

A past expert can be recalled, a new one consolidated, or risk disabled.
Frozen predictions are scored BEFORE assimilation. Regime labels are never
inputs. World groups are chronological (not assumed iid); no native sensor.
"""
from collections import deque, defaultdict
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np

from predictive_affordance import AffordanceBank, AffordanceSample, Estimate, HEADS, _cue, _features
from recurrent_planning import _int, _nonnegative, EdgeReceipt


@dataclass(frozen=True)
class PlasticSnapshot:
    bank_snapshot: str
    model: AffordanceBank | None
    priors: object
    revision: int
    expert: str | None

    def predict(self, bank, relation, source, cue):
        if bank.snapshot != self.bank_snapshot:
            raise ValueError("stale plastic snapshot")
        p = self.model.predict(bank, relation, source, cue) if self.model else {}
        out = {}
        for t in HEADS:
            prior = self.priors.get((relation, t), .5)
            if t not in p or p[t].probability is None:
                out[t] = Estimate(None, prior, "plastic_abstention")
            else:
                q = p[t]
                out[t] = Estimate(q.probability, prior, q.status, q.support, q.worlds, q.empirical_interval)
        return out


@dataclass(frozen=True)
class WorldUpdate:
    world: str
    revision: int
    used: str | None
    next_expert: str | None
    reason: str
    rows: int
    predictions: int
    losses: object
    training_rows: int
    evicted: str | None


class ContinualAffordance:
    """Chronological expert tournament with explicit replay and compute caps.

    One outstanding world ticket. Bind before observations; predict all
    candidate experts and recent-prior baseline before receipt admission.
    Learn from a rolling window with disjoint fit/select/cal groups. Candidate
    cannot be used until future-world tournament evidence arrives. Preserve
    seed expert, rotate other experts by least-recent use. A bounded global
    replay registry fails closed on exhaustion rather than forgetting spent IDs.
    """
    def __init__(self, bank, seed: AffordanceBank, *,
                 fit_worlds=8, select_worlds=4, calibrate_worlds=4,
                 fit_every=8, tournament_worlds=4, max_experts=4,
                 min_gain=.015, drift_margin=.035, min_coverage=.20,
                 min_rows=24, max_events=500_000, max_worlds=4096,
                 max_world_rows=4096, max_world_receipts=16384,
                 max_predictions=200_000, max_fit_samples=65536, train_when_stable=False):
        ints=(fit_worlds,select_worlds,calibrate_worlds,fit_every,tournament_worlds,max_experts,
              min_rows,max_events,max_worlds,max_world_rows,max_world_receipts,max_predictions,max_fit_samples)
        if (seed.bank_snapshot != bank.snapshot or not all(_int(x,1) for x in ints)
                or min(fit_worlds,select_worlds,calibrate_worlds,tournament_worlds)<2
                or max_experts<2 or not all(_nonnegative(x) and x<=1 for x in (min_gain,drift_margin,min_coverage))
                or type(train_when_stable) is not bool
                or len(seed.event_ids)>max_events or len(seed.worlds)>max_worlds
                or (fit_worlds+select_worlds+calibrate_worlds)*max_world_rows>max_fit_samples):
            raise ValueError("invalid bounded plasticity configuration")
        self.bank=bank
        self.window=deque(maxlen=fit_worlds+select_worlds+calibrate_worlds)
        self.parts=(fit_worlds,select_worlds,calibrate_worlds)
        self.fit_every=fit_every;self.tournament=tournament_worlds
        self.max_experts=max_experts;self.min_gain=min_gain;self.drift_margin=drift_margin
        self.min_coverage=min_coverage;self.min_rows=min_rows
        self.max_events=max_events;self.max_worlds=max_worlds
        self.max_world_rows=max_world_rows;self.max_world_receipts=max_world_receipts
        self.max_predictions=max_predictions;self.max_fit_samples=max_fit_samples
        self.train_when_stable=train_when_stable
        self.seed=seed.snapshot;self.active=self.seed if any(h.active for h in seed.heads.values()) else None
        self.experts={self.seed:seed};self.last_used={self.seed:0}
        self.scores={self.seed:deque(maxlen=tournament_worlds)}
        self.seen=set(seed.event_ids);self.worlds=set(seed.worlds)
        self.revision=0;self.fit_calls=0;self.fit_rows=0;self.prediction_calls=0
        self.operator_macs=0;self.feature_calls=0;self.fit_operator_macs=0
        self._pending=None;self._prior={k:h.prior for k,h in seed.heads.items()}
        self._last_fit=0;self._insufficient=0

    @property
    def snapshot(self):
        return PlasticSnapshot(self.bank.snapshot,self.experts.get(self.active),
                              MappingProxyType(dict(self._prior)),self.revision,self.active)

    def begin(self,catalog,ledger,cue):
        """Freeze all tournament predictions for a previously unseen world."""
        if (self._pending is not None or catalog.bank.snapshot!=self.bank.snapshot
                or ledger.catalog is not catalog or ledger.receipts
                or catalog.world in self.worlds or len(self.worlds)>=self.max_worlds):
            raise ValueError("new untouched world required")
        keys=tuple(catalog.proposals)
        calls=len(keys)*len(self.experts)
        if len(keys)>self.max_world_rows or calls>self.max_predictions:
            raise ValueError("world scoring budget")
        c=_cue(cue,self.bank.dim)
        snapshot=self.snapshot;baseline=dict(self._prior)
        # Geometry contractions are identical for all experts. Share the
        # expensive operator applications; only small heads are per-expert.
        table={ident:{} for ident in self.experts}
        for k in keys:
            x=_features(self.bank,k[1],catalog.anchor(k[0]),c)
            for ident,expert in self.experts.items():
                estimates={}
                for t in HEADS:
                    head=expert.heads.get((k[1],t))
                    q=head.predict(x) if head is not None else None
                    prior=baseline.get((k[1],t),.5)
                    estimates[t]=(Estimate(None,prior,"plastic_abstention") if q is None or q.probability is None
                                  else Estimate(q.probability,prior,q.status,q.support,q.worlds,q.empirical_interval))
                table[ident][k]=estimates
        self.prediction_calls+=calls;self.feature_calls+=len(keys)
        self.operator_macs+=sum(3*catalog.bank.model(k[1]).operator.macs for k in keys)
        self._pending=(catalog,ledger,c,snapshot,baseline,table)
        return snapshot

    def cancel(self):
        """Abandon a ticket; do not make a partially observed world reusable."""
        if self._pending is None:raise ValueError("no open world")
        catalog,ledger,*_=self._pending
        used=ledger.used_events
        if self.seen&used or len(self.seen|used)>self.max_events:
            raise ValueError("global event budget or replay")
        self.seen.update(used);self.worlds.add(catalog.world);self._pending=None
        self.revision+=1;self._insufficient+=1
        for history in self.scores.values():history.append(None)
        if self._insufficient>=self.tournament:self.active=None

    def finish(self,ledger,trials):
        """Trials are (initial receipt, recovery receipt tuple) from the ledger.

        Each physical trial/key is used once per world, every sample event
        is globally fresh, and all ledger IDs (including unselected events)
        become spent. A conflicted selected trial rejects the batch, not the old expert.
        """
        if self._pending is None:raise ValueError("no pending world")
        c,l,cue,issued,priors,pred=self._pending
        if (ledger is not l or ledger.catalog is not c
                or len(ledger.receipts)>self.max_world_receipts
                or len(ledger.used_events)>self.max_world_receipts
                or self.seen&ledger.used_events or len(self.seen|ledger.used_events)>self.max_events):
            raise ValueError("world evidence mismatch, replay or receipt budget")
        rows=[];keys=set();events=set()
        for initial,trace in trials:
            if not isinstance(initial,EdgeReceipt):raise ValueError("external initial receipt required")
            key=initial.source,initial.relation
            if key in keys or len(keys)>=self.max_world_rows:raise ValueError("duplicate or excess world trials")
            s=AffordanceSample.from_evidence(c,l,cue,initial,trace)
            if events.intersection(s.events):raise ValueError("shared trial event")
            keys.add(key);events.update(s.events);rows.append((key,s))
        if not rows:raise ValueError("empty world batch")
        # Score before any fit. Every row uses the same prior if unsupported.
        losses={};baseline=[];values={ident:[] for ident in pred}
        for key,s in rows:
            for t in HEADS:
                y=getattr(s,t)
                if y is None:continue
                q=priors.get((s.relation,t),.5)
                b=(q-y)**2;baseline.append(b)
                for ident,table in pred.items():
                    v=table[key][t].probability
                    values[ident].append(((q if v is None else v)-y)**2)
        b=float(np.mean(baseline));losses[None]=(b,0.)
        for ident,vals in values.items():
            coverage=sum(pred[ident][key][t].probability is not None
                         for key,s in rows for t in HEADS if getattr(s,t) is not None)/len(baseline)
            loss=float(np.mean(vals));losses[ident]=(loss,coverage)
            self.scores[ident].append((loss-b,coverage) if len(baseline)>=self.min_rows else None)
        self._insufficient=0 if len(baseline)>=self.min_rows else self._insufficient+1
        self.seen.update(ledger.used_events);self.worlds.add(c.world)
        self.window.append(tuple(s for _,s in rows));self.revision+=1;self._pending=None
        # The baseline is continual even when all experts abstain. Smooth
        # over the most recent tournament-sized window, not a future label.
        totals=defaultdict(lambda:[1,2])
        for batch in list(self.window)[-self.tournament:]:
            for s in batch:
                for t in HEADS:
                    y=getattr(s,t)
                    if y is not None:
                        a=totals[s.relation,t];a[0]+=y;a[1]+=1
        self._prior.update({k:v[0]/v[1] for k,v in totals.items()})
        old=self.active;reason="retain" if old else "abstain"
        ready={}
        for ident,history in self.scores.items():
            if len(history)==self.tournament and all(x is not None for x in history):
                delta,cov=np.mean(history,axis=0)
                if cov>=self.min_coverage and delta<=-self.min_gain:ready[ident]=float(delta)
        # Rapid fail-soft suspension after two fresh poor scored worlds.
        if old is not None and len(self.scores[old])>=2:
            last=list(self.scores[old])[-2:]
            if all(x is not None for x in last) and np.mean([x[0] for x in last])>self.drift_margin:
                self.active=None;reason="drift_suspend"
                ready.pop(old,None);self.scores[old].clear()
        if ready:
            top=min(ready,key=lambda i:(ready[i],i))
            if self.active is None or (top!=self.active and
                    (self.active not in ready or ready[top]+self.min_gain<ready[self.active])):
                self.active=top;reason="tournament_promote"
        elif self.active is not None:
            history=self.scores[self.active]
            if self._insufficient>=self.tournament:
                self.active=None;reason="sparse_feedback_suspend"
            elif len(history)==self.tournament and all(x is not None for x in history):
                self.active=None;reason="no_recent_gain"
        if self.active is not None:self.last_used[self.active]=self.revision
        fit_rows=0;evicted=None
        if (len(self.window)==self.window.maxlen and self.revision-self._last_fit>=self.fit_every
                and (self.active is None or self.train_when_stable)):
            a,bn,_=self.parts;w=list(self.window)
            blocks=[tuple(s for batch in p for s in batch) for p in (w[:a],w[a:a+bn],w[a+bn:])]
            fit_rows=sum(map(len,blocks));self.fit_rows+=fit_rows;self.fit_calls+=1;self._last_fit=self.revision
            self.fit_operator_macs+=sum(3*self.bank.model(s.relation).operator.macs for block in blocks for s in block)
            candidate=AffordanceBank.fit(self.bank,*blocks,min_bin=16,min_worlds=2,max_samples=self.max_fit_samples)
            # Candidate has never been scored in the independent future-world tournament.
            if any(h.active for h in candidate.heads.values()) and candidate.snapshot not in self.experts:
                if len(self.experts)>=self.max_experts:
                    eligible=set(self.experts)-{self.seed,self.active}
                    if eligible:
                        evicted=min(eligible,key=lambda i:(self.last_used[i],i))
                        del self.experts[evicted],self.scores[evicted],self.last_used[evicted]
                if len(self.experts)<self.max_experts:
                    self.experts[candidate.snapshot]=candidate
                    self.scores[candidate.snapshot]=deque(maxlen=self.tournament)
                    self.last_used[candidate.snapshot]=self.revision
        return WorldUpdate(c.world,self.revision,issued.expert,self.active,reason,len(baseline),
                           len(pred)*len(baseline),MappingProxyType(losses),fit_rows,evicted)
