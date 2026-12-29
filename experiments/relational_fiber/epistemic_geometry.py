"""RFC-08: grouped sparse prequential plasticity and epistemic geometry.

Context fields and opaque world boundaries are supplied. No regime ID,
hidden edge label, remote observation or reset is available to the learner.
Only fresh physical traversal receipts supervise candidate experts.
"""
from collections import defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
import math
import numpy as np

from predictive_affordance import (AffordanceBank, AffordanceSample, Estimate,
                                    HEADS, FEATURES, _features, _cue, _sigmoid)
from emergent_roles import _frozen
from recurrent_planning import _int, _nonnegative, EdgeReceipt

TARGETS=("available","nominal")
FEATURE_IDS=(0,1,2,3,5,7)


def _vector(features,relation,relations):
    return np.r_[np.asarray(features)[list(FEATURE_IDS)],
                 [float(relation==r) for r in relations[1:]]]


def _cell(features):
    return int(np.searchsorted((-.3,.3),features[0],side="right"))


def _entropy(p):
    p=float(np.clip(p,1e-8,1-1e-8))
    return -p*math.log(p)-(1-p)*math.log(1-p)


@dataclass(frozen=True)
class SparseHead:
    target: str
    relations: tuple
    mean: np.ndarray
    scale: np.ndarray
    coeff: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    prior: float
    bins: tuple
    select_gain: float
    cal_gain: float

    def predict(self,x,r):
        if r not in self.relations:return Estimate(None,self.prior,"unknown_relation")
        a=_vector(x,r,self.relations)
        pad=.15*np.maximum(self.upper-self.lower,.1)+.025
        if np.any(a<self.lower-pad) or np.any(a>self.upper+pad):
            return Estimate(None,self.prior,"outside_sparse_support")
        p=float(_sigmoid(np.r_[1.,(a-self.mean)/self.scale]@self.coeff))
        n,w,avg=self.bins[min(4,int(p*5))]
        if n<4 or w<2:return Estimate(None,self.prior,"insufficient_sparse_calibration",n,w)
        return Estimate(float((n*avg+8*p)/(n+8)),self.prior,"sparse_candidate",n,w)


@dataclass(frozen=True)
class SparseExpert:
    bank_snapshot: str
    snapshot: str
    heads: object
    worlds: frozenset
    events: frozenset

    def estimates(self,x,r):
        out={}
        for t in TARGETS:
            h=self.heads.get(t)
            out[t]=h.predict(x,r) if h is not None else Estimate(None,.5,"no_sparse_head")
        return out


@dataclass(frozen=True)
class ExperienceRow:
    sample: AffordanceSample
    features: np.ndarray


def select_replay(rows,limit):
    """Deterministic stratified selection of existing training receipts.

    Retain one row per world/cell/action stratum round-robin before repeats.
    Never copies/creates samples, touches validation/calibration, or claims
    statistical representativeness of the unreachable graph.
    """
    if not _int(limit):raise ValueError("invalid replay cap")
    if len(rows)<=limit:return tuple(rows)
    buckets=defaultdict(deque)
    for r in rows:buckets[r.sample.world,r.sample.relation,_cell(r.features)].append(r)
    keys=sorted(buckets);out=[]
    while keys and len(out)<limit:
        nxt=[]
        for k in keys:
            if len(out)>=limit:break
            out.append(buckets[k].popleft())
            if buckets[k]:nxt.append(k)
        keys=nxt
    return tuple(out)


def fit_sparse(bank,parts,*,min_rows=(48,20,20),min_gain=.025,ridge=.06):
    """Pool relation geometry while retaining one-hot relation offsets.

    Input rows are receipt-derived and grouped in disjoint chronological
    worlds. The lower support thresholds are explicit experimental choices.
    Separate selection/calibration gates, then future-world tournament.
    """
    parts=tuple(tuple(a) for a in parts)
    if (len(parts)!=3 or len(min_rows)!=3 or not all(_int(q,1) for q in min_rows)
            or not _nonnegative(min_gain) or min_gain>=1 or not _nonnegative(ridge) or ridge<=0):
        raise ValueError("invalid sparse split configuration")
    if len(bank.relations)>32:raise ValueError("bounded relation count")
    worlds=set();events=set()
    for part in parts:
        pw={r.sample.world for r in part}
        if worlds&pw:raise ValueError("sparse split world overlap")
        worlds.update(pw)
        for row in part:
            s=row.sample
            if (not isinstance(s,AffordanceSample) or np.asarray(row.features).shape!=(FEATURES,)
                    or not np.isfinite(row.features).all() or s.available not in (0,1)
                    or s.nominal not in (None,0,1) or not s.events or len(set(s.events))!=len(s.events)
                    or s.bank_snapshot!=bank.snapshot or events.intersection(s.events)
                    or bank.seen_events.intersection(s.events) or s.relation not in bank.relations):
                raise ValueError("sparse split event or operator overlap")
            events.update(s.events)
    heads={};rels=tuple(bank.relations)
    for t in TARGETS:
        def array(part):
            rows=[r for r in part if getattr(r.sample,t) is not None]
            x=np.asarray([_vector(r.features,r.sample.relation,rels) for r in rows]);y=np.array([getattr(r.sample,t) for r in rows],float)
            w=[r.sample.world for r in rows]
            return x,y,w
        (x,y,w),(v,z,wv),(c,q,wc)=map(array,parts)
        if any(len(a)<k or len(set(g))<4 for a,k,g in zip((y,z,q),min_rows,(w,wv,wc))):continue
        if min(y.sum(),len(y)-y.sum())<4:continue
        mu=x.mean(axis=0);sd=np.maximum(x.std(axis=0),.05)
        # World-balanced fitting avoids overweighting unusually long episodes.
        counts={k:w.count(k) for k in set(w)}
        weights=np.array([1/counts[k] for k in w]);weights/=weights.sum()
        prior=float((y@weights*len(y)+1)/(len(y)+2))
        a=np.column_stack([np.ones(len(x)),(x-mu)/sd])
        coeff=np.zeros(a.shape[1]);coeff[0]=math.log(prior/(1-prior))
        penalty=np.full(len(coeff),ridge);penalty[0]=1e-7
        def objective(b):
            logits=a@b
            return float(weights@(np.logaddexp(0,logits)-y*logits)+.5*np.sum(penalty*b*b))
        for _ in range(24):
            p=_sigmoid(a@coeff);g=a.T@(weights*(p-y))+penalty*coeff
            h=(a.T*(weights*p*(1-p)))@a+np.diag(penalty)
            step=np.linalg.solve(h,g);old=objective(coeff);alpha=1.
            while alpha>=1e-5:
                nxt=coeff-alpha*step
                if objective(nxt)<=old+1e-12:break
                alpha*=.5
            if alpha<1e-5:break
            coeff=nxt
            if np.linalg.norm(alpha*step)<1e-7:break
        raw=lambda d:_sigmoid(np.column_stack([np.ones(len(d)),(d-mu)/sd])@coeff)
        pv,pc=raw(v),raw(c)
        def gain(p,l,ws):
            # Paired losses, equal weight to worlds; no iid claim.
            a=np.mean([np.mean((p[np.array(ws)==k]-l[np.array(ws)==k])**2) for k in sorted(set(ws))])
            b=np.mean([np.mean((prior-l[np.array(ws)==k])**2) for k in sorted(set(ws))])
            return float(1-a/max(b,1e-12))
        gv,gc=gain(pv,z,wv),gain(pc,q,wc)
        if min(gv,gc)<min_gain:continue
        bins=[]
        for j in range(5):
            ix=np.flatnonzero(np.minimum(4,(pc*5).astype(int))==j)
            bins.append((len(ix),len({wc[i] for i in ix}),float(q[ix].mean()) if len(ix) else prior))
        heads[t]=SparseHead(t,rels,_frozen(mu),_frozen(sd),_frozen(coeff),_frozen(x.min(axis=0)),
                            _frozen(x.max(axis=0)),prior,tuple(bins),gv,gc)
    payload=sha256(repr((bank.snapshot,sorted(events),sorted(worlds),min_rows,min_gain,ridge)).encode())
    for k,h in sorted(heads.items()):
        payload.update(repr((k,h.relations,h.prior,h.bins,h.select_gain,h.cal_gain)).encode())
        for a in (h.mean,h.scale,h.coeff,h.lower,h.upper):payload.update(a.tobytes())
    return SparseExpert(bank.snapshot,payload.hexdigest(),MappingProxyType(heads),frozenset(worlds),frozenset(events))


def _expert_predictions(expert,x,r,priors):
    if isinstance(expert,AffordanceBank):
        estimates={t:expert.heads[r,t].predict(x) for t in TARGETS if (r,t) in expert.heads}
    elif isinstance(expert,SparseExpert):estimates=expert.estimates(x,r)
    else:estimates={}
    out={}
    for t in HEADS:
        q=estimates.get(t);prior=priors.get((r,t),.5)
        out[t]=Estimate(None,prior,"epistemic_abstention") if q is None or q.probability is None else Estimate(
            q.probability,prior,q.status,q.support,q.worlds,q.empirical_interval)
    return out


@dataclass(frozen=True)
class EpistemicSnapshot:
    bank_snapshot: str
    expert: object
    expert_id: str | None
    priors: object
    revision: int

    def predict(self,bank,relation,source,cue):
        if bank.snapshot!=self.bank_snapshot:raise ValueError("stale epistemic snapshot")
        if bank.model(relation) is None:return {t:Estimate(None,.5,"unknown_relation") for t in HEADS}
        return _expert_predictions(self.expert,_features(bank,relation,source,cue),relation,self.priors)


@dataclass(frozen=True)
class EpistemicValue:
    leverage: float
    disagreement: float
    entropy: float
    escape: float
    cell: int


@dataclass(frozen=True)
class WorldTicket:
    scope: str
    catalog: object
    cue: np.ndarray
    snapshot: EpistemicSnapshot
    features: object
    values: object
    predictions: object
    priors: object


@dataclass(frozen=True)
class Score:
    n: int
    coverage: float
    loss: float
    prior_loss: float
    cells: frozenset
    actions: frozenset
    positive: int

    @property
    def excess(self):return self.loss-self.prior_loss


@dataclass(frozen=True)
class Update:
    expert_before: str | None
    expert_after: str | None
    reason: str
    rows: int
    fit_rows: int
    candidate: str | None
    scores: object
    regime: int


class EpistemicLearner:
    """Bounded pooled evidence gate; separate world groups, causal replay.

    A world contributes one aggregate score, with one primary label per
    distinct observed action. Four or more sparse worlds can jointly supply
    enough fresh support. Candidate heads never learn from their own future
    tournament data until a later candidate fit. No propensity correction
    for unreachable actions; independent evaluator tests that limitation.
    """
    def __init__(self,bank,seed,*,parts=(16,8,8),fit_every=8,tournament=12,
                 min_edges=24,min_worlds=4,margin=.035,min_gain=.018,min_coverage=.30,
                 max_experts=4,max_events=500_000,max_worlds=4096,max_keys=4096,
                 max_receipts=8192,max_feature_calls=200_000,max_fit_rows=65536):
        if (seed.bank_snapshot!=bank.snapshot or len(parts)!=3
                or not all(_int(n,4) for n in parts) or any(tournament<n for n in (min_worlds,4))
                or not all(_int(n,1) for n in (fit_every,tournament,min_edges,min_worlds,max_experts,max_events,max_worlds,max_keys,max_receipts,max_feature_calls,max_fit_rows))
                or max_experts<2 or not all(_nonnegative(p) and p<=1 for p in (margin,min_gain,min_coverage))
                or len(seed.event_ids)>max_events or len(seed.worlds)>max_worlds):
            raise ValueError("invalid epistemic budget")
        self.bank=bank;self.seed=seed.snapshot;self.experts={self.seed:seed}
        self.active=self.seed if any(h.active for h in seed.heads.values()) else None
        self.last_used={self.seed:0};self.history={self.seed:deque(maxlen=tournament)}
        self.rows=deque(maxlen=sum(parts));self.parts=parts;self.fit_every=fit_every
        self.tournament=tournament;self.min_edges=min_edges;self.min_worlds=min_worlds
        self.margin=margin;self.min_gain=min_gain;self.min_coverage=min_coverage
        self.max_experts=max_experts;self.max_events=max_events;self.max_worlds=max_worlds
        self.max_keys=max_keys;self.max_receipts=max_receipts;self.max_feature_calls=max_feature_calls;self.max_fit_rows=max_fit_rows
        self.seen=set(seed.event_ids);self.worlds=set(seed.worlds);self.priors={k:h.prior for k,h in seed.heads.items()}
        self.revision=0;self.regime=0;self.last_fit=0;self.fit_calls=0;self.fit_rows=0
        self.feature_calls=0;self.expert_scores=0;self.operator_macs=0
        self._pending=None;self._last_support=0

    @property
    def snapshot(self):
        return EpistemicSnapshot(self.bank.snapshot,self.experts.get(self.active),self.active,
                                 MappingProxyType(dict(self.priors)),self.revision)

    def acquisition_quota(self,maximum,*,stable=3):
        """Evidence-driven resource arbitration before the next world.

        Reduce optional acquisition only after fresh paired improvement and
        coverage. No phase label, future outcome or hidden topology input.
        """
        if not _int(maximum) or not _int(stable):raise ValueError("invalid acquisition quota")
        if self.active is None:return maximum
        recent=[s for s in list(self.history[self.active])[-6:] if s.n]
        enough=(len(recent)>=4 and sum(s.n for s in recent)>=self.min_edges
                and len(set().union(*(s.cells for s in recent)))>=2)
        if enough and np.mean([s.excess for s in recent])<=-.03 and np.mean([s.coverage for s in recent])>=.60:
            return min(stable,maximum)
        return maximum

    def begin(self,catalog,ledger,cue):
        if (self._pending is not None or ledger.catalog is not catalog or ledger.receipts
                or catalog.bank.snapshot!=self.bank.snapshot or catalog.world in self.worlds
                or len(self.worlds)>=self.max_worlds or len(catalog.proposals)>self.max_keys
                or len(catalog.proposals)*len(self.experts)>self.max_feature_calls):
            raise ValueError("fresh bounded world ticket required")
        cue=_cue(cue,self.bank.dim);snap=self.snapshot
        # A small regularized information geometry; recent physical experience
        # only. Include the intercept; novelty is leverage, not true information gain.
        grams={r:np.eye(5)*2 for r in self.bank.relations}
        for batch in self.rows:
            for row in batch:
                f=np.r_[1.,row.features[:4]]
                grams[row.sample.relation]+=np.outer(f,f)
        inverse={r:np.linalg.inv(g) for r,g in grams.items()}
        features={};pred={i:{} for i in self.experts}
        for k in catalog.proposals:
            x=_frozen(_features(self.bank,k[1],catalog.anchor(k[0]),cue));features[k]=x
            for i,e in self.experts.items():pred[i][k]=MappingProxyType(_expert_predictions(e,x,k[1],snap.priors))
        values={}
        def p_for(table,key,target):
            q=table[key][target]
            return q.prior if q.probability is None else q.probability
        for k,x in features.items():
            f=np.r_[1.,x[:4]]
            leverage=float(np.log1p(f@inverse[k[1]]@f))
            p=[a[k]["nominal"].probability for a in pred.values() if a[k]["nominal"].probability is not None]
            prob=float(np.mean(p)) if p else snap.priors.get((k[1],"nominal"),.5)
            disagreement=max(0.,_entropy(prob)-float(np.mean([_entropy(q) for q in p]))) if len(p)>=2 else 0.
            destination=catalog.proposals[k].target
            escape=.5
            if destination is not None and snap.expert_id is not None:
                tab=pred[snap.expert_id]
                escape=max(p_for(tab,(destination,r),"available") for r in catalog.costs)
            values[k]=EpistemicValue(leverage,disagreement,_entropy(prob),float(escape),_cell(x))
        self.feature_calls+=len(features);self.expert_scores+=len(features)*len(self.experts)
        self.operator_macs+=sum(3*self.bank.model(k[1]).operator.macs for k in features)
        ticket=WorldTicket(catalog.scope,catalog,cue,snap,MappingProxyType(features),MappingProxyType(values),
                           MappingProxyType({i:MappingProxyType(v) for i,v in pred.items()}),snap.priors)
        self._pending=(catalog,ledger,cue,ticket)
        return ticket

    def finish(self,ledger):
        """Use first uncontested actual traversal per action; no pseudo-labels."""
        if self._pending is None:raise ValueError("no open ticket")
        c,l,cue,t=self._pending
        used=l.used_events
        if (ledger is not l or ledger.catalog is not c or len(used)>self.max_receipts
                or self.seen&used or self.bank.seen_events.intersection(used)
                or len(self.seen|used)>self.max_events):
            raise ValueError("receipt scope, replay, or budget")
        first={}
        for e in ledger.receipts:
            if e.kind=="traversal" and ledger.edge(e.source,e.relation).status!="conflict":
                first.setdefault((e.source,e.relation),e)
        rows=[]
        for k,e in first.items():
            s=AffordanceSample.from_evidence(c,l,cue,e)
            rows.append(ExperienceRow(s,t.features[k]))
        # Paired primary target, one label per action (not two correlated labels).
        # Grouped future score is computed before fitting or prior updates.
        scored={}
        for ident,table in t.predictions.items():
            loss=[];base=[];present=0;cells=set();actions=set();pos=0
            for k,e in first.items():
                target="nominal" if c.proposals[k].target is not None else "available"
                y=int(e.outcome=="traversed" and (target=="available" or e.destination==c.proposals[k].target))
                q=table[k][target];p=q.prior if q.probability is None else q.probability
                base.append((q.prior-y)**2);loss.append((p-y)**2);present+=q.probability is not None
                cells.add(t.values[k].cell);actions.add(k[1]);pos+=y
            score=Score(len(loss),present/max(1,len(loss)),float(np.mean(loss)) if loss else 0.,
                        float(np.mean(base)) if base else 0.,frozenset(cells),frozenset(actions),pos)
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
        def eligible(history,*,fast=False):
            h=[q for q in history if q.n]
            n=sum(q.n for q in h);cells=set().union(*(q.cells for q in h))
            acts=set().union(*(q.actions for q in h));pos=sum(q.positive for q in h)
            if (len(h)<(3 if fast else self.min_worlds) or n<(12 if fast else self.min_edges)
                    or len(cells)<2 or len(acts)<min(2,len(c.costs)) or min(pos,n-pos)<2):
                return None
            return float(np.mean([q.excess for q in h])),float(np.mean([q.coverage for q in h]))
        old=self.active;reason="retain" if old else "abstain"
        ready={}
        for i,h in self.history.items():
            s=eligible(h)
            if s and s[0]<=-self.min_gain and s[1]>=self.min_coverage:ready[i]=s[0]
        if old is not None:
            fast=eligible(list(self.history[old])[-4:],fast=True)
            if fast and fast[0]>self.margin:
                self.regime+=1;self.active=None;reason="drift_suspend"
                ready.pop(old,None);self.history[old].clear()
            elif self.revision-self._last_support>=self.tournament:
                self.active=None;reason="no_fresh_evidence"
            elif len(self.history[old])==self.tournament and old not in ready:
                s=eligible(self.history[old])
                if s:self.active=None;reason="no_pooled_gain"
                # A long window of insufficient evidence is not a permanent
                # license to use a historical expert.
                else:self.active=None;reason="pooled_support_suspend"
        if ready:
            top=min(ready,key=lambda i:(ready[i],i))
            if self.active is None or (top!=self.active and (self.active not in ready or ready[top]+self.min_gain<ready[self.active])):
                self.active=top;reason="pooled_promote"
        if self.active is not None:self.last_used[self.active]=self.revision
        fit_rows=0;candidate_id=None
        if (self.active is None and len(self.rows)==self.rows.maxlen and self.revision-self.last_fit>=self.fit_every):
            w=list(self.rows);a,b,_=self.parts
            parts=[tuple(r for batch in p for r in batch) for p in (w[:a],w[a:a+b],w[a+b:])]
            # Hold selection/calibration fixed; only thin the training replay.
            room=self.max_fit_rows-len(parts[1])-len(parts[2])
            if room>=0:parts[0]=select_replay(parts[0],room)
            fit_rows=sum(map(len,parts))
            if room>=0 and fit_rows<=self.max_fit_rows:
                self.last_fit=self.revision;self.fit_calls+=1;self.fit_rows+=fit_rows
                candidate=fit_sparse(self.bank,parts)
                if "nominal" in candidate.heads and candidate.snapshot not in self.experts:
                    if len(self.experts)>=self.max_experts:
                        candidates=set(self.experts)-{self.seed,self.active}
                        if candidates:
                            evict=min(candidates,key=lambda i:(self.last_used[i],i))
                            del self.experts[evict],self.last_used[evict],self.history[evict]
                    if len(self.experts)<self.max_experts:
                        candidate_id=candidate.snapshot
                        self.experts[candidate_id]=candidate;self.last_used[candidate_id]=self.revision
                        self.history[candidate_id]=deque(maxlen=self.tournament)
        return Update(old,self.active,reason,len(rows),fit_rows,candidate_id,MappingProxyType(scored),self.regime)
