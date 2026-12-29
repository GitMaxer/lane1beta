"""RFC-09 evidence-balanced continual context memory; no regime labels.

World-balanced, relation/cue-stratified *future* scores and bounded context
fingerprints. Fingerprints propose a recall preference, never activate an
expert by themselves. Training balances existing receipts only, never
changes selection/calibration partitions or creates labels.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from types import MappingProxyType
import math
import numpy as np
from epistemic_geometry import (EpistemicLearner, ExperienceRow, Score, Update,
                                fit_sparse, select_replay, _cell, TARGETS)
from predictive_affordance import AffordanceSample
from recurrent_planning import _int, _nonnegative


@dataclass(frozen=True)
class CellScore:
    key: tuple
    n: int
    present: int
    loss: float
    prior_loss: float
    positive: int

    @property
    def excess(self):return self.loss-self.prior_loss


@dataclass(frozen=True)
class BalancedScore:
    worlds: int
    n: int
    cells: int
    excess: float
    coverage: float
    good: int
    worst: float
    signature: object


def balanced_summary(history,*,min_worlds=4,min_rows=24,min_cells=3,min_cell_worlds=2,min_cell_rows=3,min_actions=2):
    """Equal cell weight, equal contributing world weight inside each cell.

    Support counts include only qualifying cells. No iid confidence claim,
    and no inference about never observed cells.
    """
    history=tuple(history);by=defaultdict(list)
    for i,batch in enumerate(history):
        for s in batch:by[s.key].append((i,s))
    valid={k:v for k,v in by.items() if len(v)>=min_cell_worlds and sum(s.n for _,s in v)>=min_cell_rows}
    n=sum(s.n for v in valid.values() for _,s in v)
    worlds={i for v in valid.values() for i,s in v};positive=sum(s.positive for v in valid.values() for _,s in v)
    if (len(worlds)<min_worlds or n<min_rows or len(valid)<min_cells or min(positive,n-positive)<2
            or len({k[0] for k in valid})<min_actions or len({k[1] for k in valid})<2):return None
    loss=[float(np.mean([s.excess for _,s in v])) for v in valid.values()]
    coverage=[float(np.mean([s.present/s.n for _,s in v])) for v in valid.values()]
    sig={k:float(np.mean([s.positive/s.n for _,s in v])) for k,v in valid.items()}
    return BalancedScore(len(worlds),n,len(valid),float(np.mean(loss)),float(np.mean(coverage)),
                         sum(a<0 for a in loss),max(loss),MappingProxyType(sig))


def balanced_fit_rows(rows,*,ratio=2.,floor=8,max_rows=65536):
    """Fit-only deterministic cell cap; round robin by actual world per cell.

    The cap preserves sparse strata where possible; it cannot invent missing
    support or debias inaccessible actions. Selection/calibration untouched.
    """
    if not _nonnegative(ratio) or ratio<1 or not _int(floor,1) or not _int(max_rows):
        raise ValueError("invalid fit balancing budget")
    if not rows:return ()
    groups=defaultdict(list)
    for row in rows:groups[row.sample.relation,_cell(row.features)].append(row)
    cap=max(floor,int(math.ceil(ratio*float(np.median([len(v) for v in groups.values()])))))
    selected=tuple(r for k in sorted(groups) for r in select_replay(groups[k],cap))
    return select_replay(selected,max_rows)


@dataclass
class ContextEngram:
    """Bounded observed feature-cell outcome signature, indexed by expert ID."""
    means: dict
    counts: dict
    updates: int=0

    def accumulate(self,batch,*,decay=.85):
        self.updates+=1
        for s in batch:
            k=s.key;v=s.positive/s.n
            self.means[k]=v if k not in self.means else decay*self.means[k]+(1-decay)*v
            self.counts[k]=min(255,self.counts.get(k,0)+1)

    def distance(self,signature):
        common=[k for k in signature if self.counts.get(k,0)>=2]
        if len(common)<3:return None
        return float(np.mean([(signature[k]-self.means[k])**2 for k in common]))


class BalancedContextLearner(EpistemicLearner):
    """Conservative active-context inference from fresh, paired receipts.

    Reuse RFC08 geometry and pre-issued probabilities. Each expert's grouped
    tournament is separate; no historical fingerprint licenses an action.
    Birth/fit rules deliberately preserve the seed and chronological splits.
    """
    def __init__(self,*args,min_cells=3,confirmation=2,worst_cell=.12,fit_balance=True,**kwargs):
        super().__init__(*args,**kwargs)
        if not _int(min_cells,2) or not _int(confirmation,1) or not _nonnegative(worst_cell):
            raise ValueError("invalid context evidence gate")
        self.min_cells=min_cells;self.confirmation=confirmation;self.worst_cell=worst_cell
        self.fit_balance=bool(fit_balance)
        self.balanced={self.seed:deque(maxlen=self.tournament)};self.streak={self.seed:0}
        self.contexts={self.seed:ContextEngram({}, {})}
        self.context_births=0;self.context_recalls=0;self.context_switches=0
        self.balance_dropped=0;self.fingerprint_ties=0
        self.last_balanced=None;self.last_context=None;self.last_reason="initial_seed"

    def _ready(self,history,*,fast=False):
        return balanced_summary(history,min_worlds=3 if fast else self.min_worlds,
                                min_rows=12 if fast else self.min_edges,min_cells=min(2,self.min_cells) if fast else self.min_cells,
                                min_cell_worlds=2,min_cell_rows=2 if fast else 3,min_actions=min(2,len(self.bank.relations)))

    def _qualified(self,s):
        return (s is not None and s.excess<=-self.min_gain and s.coverage>=self.min_coverage
                and s.good>=math.ceil(.60*s.cells) and s.worst<=self.worst_cell)

    def acquisition_quota(self,maximum,*,stable=3):
        if not _int(maximum) or not _int(stable):raise ValueError("invalid acquisition quota")
        if self.active is None:return maximum
        q=self._ready(list(self.balanced[self.active])[-6:])
        if self._qualified(q) and q.excess<=-.03 and q.coverage>=.60:return min(stable,maximum)
        return maximum

    def _eviction_candidate(self,candidates):
        """Default RFC-09 policy; subclasses can alter retention, not evidence gates."""
        return min(candidates,key=lambda i:(self.last_used[i],i))

    def finish(self,ledger):
        if self._pending is None:raise ValueError("no open ticket")
        c,l,cue,t=self._pending;used=l.used_events
        if (ledger is not l or ledger.catalog is not c or len(used)>self.max_receipts
                or self.seen&used or self.bank.seen_events.intersection(used)
                or len(self.seen|used)>self.max_events):
            raise ValueError("receipt scope, replay, or budget")
        first={}
        for e in ledger.receipts:
            if e.kind=="traversal" and ledger.edge(e.source,e.relation).status!="conflict":
                first.setdefault((e.source,e.relation),e)
        rows=[ExperienceRow(AffordanceSample.from_evidence(c,l,cue,e),t.features[k]) for k,e in first.items()]
        batches={};scored={}
        for ident,table in t.predictions.items():
            cells=defaultdict(list)
            for k,e in first.items():
                target="nominal" if c.proposals[k].target is not None else "available"
                y=int(e.outcome=="traversed" and (target=="available" or e.destination==c.proposals[k].target))
                q=table[k][target];p=q.prior if q.probability is None else q.probability
                cells[k[1],t.values[k].cell].append(((p-y)**2,(q.prior-y)**2,y,q.probability is not None))
            batch=tuple(CellScore(k,len(v),sum(x[3] for x in v),float(np.mean([x[0] for x in v])),
                                  float(np.mean([x[1] for x in v])),sum(x[2] for x in v)) for k,v in sorted(cells.items()))
            batches[ident]=batch;self.balanced[ident].append(batch)
            score=Score(len(first),float(np.mean([s.present/s.n for s in batch])) if batch else 0.,
                        float(np.mean([s.loss for s in batch])) if batch else 0.,
                        float(np.mean([s.prior_loss for s in batch])) if batch else 0.,
                        frozenset(k[1] for k in cells),frozenset(k[0] for k in cells),sum(s.positive for s in batch))
            self.history[ident].append(score);scored[ident]=score
        self.seen.update(used);self.worlds.add(c.world);self._pending=None;self.revision+=1
        self.rows.append(tuple(rows))
        if rows:self._last_support=self.revision
        totals=defaultdict(lambda:[1,2])
        for batch in list(self.rows)[-self.tournament:]:
            for row in batch:
                for target in TARGETS:
                    y=getattr(row.sample,target)
                    if y is not None:
                        a=totals[row.sample.relation,target];a[0]+=y;a[1]+=1
        self.priors.update({k:v[0]/v[1] for k,v in totals.items()})
        old=self.active;reason="retain" if old else "abstain"
        ready={}
        for ident,h in self.balanced.items():
            s=self._ready(h)
            # A recall requires a new *nonempty* world, not just age of
            # previously supportive evidence. Empty evidence resets streak.
            if self._qualified(s) and batches[ident]:
                self.streak[ident]+=1
                if self.streak[ident]>=self.confirmation:ready[ident]=s
            else:self.streak[ident]=0
        if old is not None:
            fast=self._ready(list(self.balanced[old])[-4:],fast=True)
            if fast is not None and fast.excess>self.margin:
                self.regime+=1;self.active=None;reason="drift_suspend"
                self.balanced[old].clear();self.history[old].clear();self.streak[old]=0;ready.pop(old,None)
            elif self.revision-self._last_support>=self.tournament:
                self.active=None;reason="no_fresh_evidence"
            elif len(self.balanced[old])==self.tournament and not self._qualified(self._ready(self.balanced[old])):
                self.active=None;reason="balanced_suspend"
        if ready:
            top=min(ready,key=lambda i:(ready[i].excess,i))
            close=[i for i in ready if ready[i].excess<=ready[top].excess+.006]
            distances={i:self.contexts[i].distance(ready[i].signature) for i in close}
            if len(close)>1 and all(v is not None for v in distances.values()):
                preferred=min(close,key=lambda i:(distances[i],ready[i].excess,i))
                self.fingerprint_ties+=int(preferred!=top);top=preferred
            if (self.active is None or (top!=self.active and
                    (self.active not in ready or ready[top].excess+self.min_gain<ready[self.active].excess))):
                self.active=top;reason="balanced_promote"
                if self.contexts[top].updates:self.context_recalls+=1
                if self.last_context is not None and top!=self.last_context:self.context_switches+=1
        if self.active is not None:
            self.last_used[self.active]=self.revision;self.last_context=self.active
            # Only a pre-issued expert still active AND newly qualified can
            # update a context; never the birth-world or retrospective fit.
            if self.active==old and self.active in ready and batches[self.active]:
                self.contexts[self.active].accumulate(batches[self.active])
        fit_rows=0;candidate_id=None
        if self.active is None and len(self.rows)==self.rows.maxlen and self.revision-self.last_fit>=self.fit_every:
            w=list(self.rows);a,b,_=self.parts
            parts=[tuple(r for batch in p for r in batch) for p in (w[:a],w[a:a+b],w[a+b:])]
            room=self.max_fit_rows-len(parts[1])-len(parts[2])
            if room>=0:
                before=len(parts[0])
                parts[0]=(balanced_fit_rows(parts[0],max_rows=room) if self.fit_balance else select_replay(parts[0],room))
                self.balance_dropped+=before-len(parts[0])
            fit_rows=sum(map(len,parts))
            if room>=0 and fit_rows<=self.max_fit_rows:
                self.last_fit=self.revision;self.fit_calls+=1;self.fit_rows+=fit_rows
                candidate=fit_sparse(self.bank,parts)
                if "nominal" in candidate.heads and candidate.snapshot not in self.experts:
                    if len(self.experts)>=self.max_experts:
                        candidates=set(self.experts)-{self.seed,self.active}
                        if candidates:
                            evict=self._eviction_candidate(candidates)
                            del self.experts[evict],self.last_used[evict],self.history[evict]
                            del self.balanced[evict],self.streak[evict],self.contexts[evict]
                    if len(self.experts)<self.max_experts:
                        candidate_id=candidate.snapshot
                        self.experts[candidate_id]=candidate;self.last_used[candidate_id]=self.revision
                        self.history[candidate_id]=deque(maxlen=self.tournament)
                        self.balanced[candidate_id]=deque(maxlen=self.tournament);self.streak[candidate_id]=0
                        self.contexts[candidate_id]=ContextEngram({},{});self.context_births+=1
        self.last_balanced=self._ready(self.balanced[self.active]) if self.active is not None else None
        self.last_reason=reason
        return Update(old,self.active,reason,len(rows),fit_rows,candidate_id,MappingProxyType(scored),self.regime)
