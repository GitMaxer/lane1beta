"""RFC-06: contextual affordance heads + risk-weighted RFC-05 search.

Predictions never become availability receipts. Returnability is the outcome
of a specified finite witnessed recovery experiment, NOT graph reachability.
World cues, relation labels, source anchors and receipt trust are supplied.
"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from heapq import heappop, heappush
from itertools import count
from types import MappingProxyType
import math
import numpy as np

from emergent_roles import _frozen
from recurrent_planning import (GeometricPlanner,SearchBudget,SearchResult,
    PathHypothesis,EdgeReceipt,integrate_path,_int,_id,_nonnegative)

HEADS=("available","nominal","return3")
BINS=_frozen(np.array([0.,.2,.4,.6,.8,1.000001]))
FEATURES=10


def _cue(x,d):
    a=np.asarray(x,dtype=float)
    if a.shape!=(d,) or not np.isfinite(a).all() or np.linalg.norm(a)>4.:
        raise ValueError("invalid bounded contextual field")
    return _frozen(a)


def _features(bank,relation,source,cue):
    x=np.asarray(source,dtype=float);c=_cue(cue,bank.dim)
    if x.shape!=(bank.dim,) or not np.isfinite(x).all() or np.linalg.norm(x)>4.:
        raise ValueError("invalid canonical source")
    model=bank.model(relation)
    if model is None:raise ValueError("unsupported relation")
    y=model.operator.apply(x)
    s=float(x@c);t=float(y@c)
    z2=model.operator.apply(y);z3=model.operator.apply(z2)
    u=float(z2@c);v=float(z3@c)
    # Fixed scalar contractions of observed context and geometric states.
    # No world ID, destination ID, edge availability, goal or oracle feature.
    return np.array([s,t,u,v,min(t,u,v),s*s,t*t,s*t,float(x@y),float(np.linalg.norm(c))])


@dataclass(frozen=True)
class AffordanceSample:
    bank_snapshot: str
    world: str
    scope: str
    relation: str
    source: np.ndarray
    cue: np.ndarray
    available: int
    nominal: int | None
    return3: int | None
    events: tuple[str,...]

    @classmethod
    def from_evidence(cls,catalog,ledger,cue,initial,recovery=()):
        """Derive labels only from recorded real/simulated traversal receipts.

        Recovery experiment: repeat the SAME action at most three times after
        a successful initial traversal; stop on first observed return. A
        failed trial says nothing about other possible return sequences.
        """
        if ledger.catalog.scope!=catalog.scope or not isinstance(initial,EdgeReceipt):
            raise ValueError("wrong evidence scope")
        actual={r.event_id:r for r in ledger.receipts}
        trace=tuple(recovery);all_receipts=(initial,)+trace
        if (len(trace)>3 or len({r.event_id for r in all_receipts})!=len(all_receipts)
                or any(r.scope!=catalog.scope or r.kind!="traversal" or actual.get(r.event_id)!=r
                       or ledger.edge(r.source,r.relation).status=="conflict" for r in all_receipts)):
            raise ValueError("unobserved, duplicate or conflicted traversal evidence")
        source=initial.source;r=initial.relation
        available=int(initial.outcome=="traversed")
        candidate=catalog.proposals[source,r].target
        nominal=int(available and initial.destination==candidate) if candidate is not None else None
        success=None
        if not available:
            if trace:raise ValueError("blocked initial action cannot have a recovery trace")
        else:
            node=initial.destination
            if node==source:
                if trace:raise ValueError("return trial must stop once returned")
                success=1
            elif trace:
                for i,rec in enumerate(trace):
                    if rec.source!=node or rec.relation!=r:
                        raise ValueError("noncontiguous or inconsistent recovery policy")
                    node=rec.destination
                    if node==source:
                        if i!=len(trace)-1:raise ValueError("return trial continued after success")
                        success=1
                if success is None:
                    if len(trace)!=3:raise ValueError("incomplete recovery trial, not a negative label")
                    success=0
        return cls(catalog.bank.snapshot,catalog.world,catalog.scope,r,
                   _frozen(catalog.anchor(source)),_cue(cue,catalog.bank.dim),available,nominal,success,
                   tuple(rec.event_id for rec in all_receipts))


def _sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-35.,35.)))


def _brier(p,y):
    return float(np.mean((p-y)**2))


@dataclass(frozen=True)
class ReliabilityBin:
    count: int
    worlds: int
    mean: float
    low: float
    high: float


@dataclass(frozen=True)
class Estimate:
    probability: float | None
    prior: float
    status: str
    support: int=0
    worlds: int=0
    empirical_interval: tuple[float,float] | None=None


@dataclass(frozen=True)
class AffordanceHead:
    relation: str
    target: str
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    feature_min: np.ndarray
    feature_max: np.ndarray
    prior: float
    active: bool
    validation_gain: float
    calibration_gain: float
    bins: tuple[ReliabilityBin,...]
    min_bin: int
    min_worlds: int

    def raw(self,x):
        return float(_sigmoid(np.r_[1.,(x-self.mean)/self.scale]@self.coefficients))

    def predict(self,x):
        if not self.active:return Estimate(None,self.prior,"no_independent_gain")
        pad=.05*np.maximum(self.feature_max-self.feature_min,.1)
        if np.any(x<self.feature_min-pad) or np.any(x>self.feature_max+pad):
            return Estimate(None,self.prior,"outside_feature_support")
        p=self.raw(x)
        j=min(len(self.bins)-1,int(np.searchsorted(BINS,p,side="right")-1))
        b=self.bins[j]
        if b.count<self.min_bin or b.worlds<self.min_worlds:
            return Estimate(None,self.prior,"insufficient_bin_support",b.count,b.worlds)
        # Fixed shrinkage toward the bin's measured frequency. Wilson-style
        # row interval is descriptive; clustered worlds violate iid.
        value=(b.count*b.mean+16*p)/(b.count+16)
        return Estimate(float(value),self.prior,"predictive_candidate",b.count,b.worlds,(b.low,b.high))


def _fit_head(relation,target,parts,*,min_gain,min_bin,min_worlds,ridge):
    def data(rows):
        usable=[(x,s) for x,s in rows if getattr(s,target) is not None]
        if not usable:return np.empty((0,FEATURES)),np.empty(0),[]
        return np.asarray([x for x,s in usable]),np.array([getattr(s,target) for x,s in usable],float),[s.world for x,s in usable]
    (x,y,w),(v,z,wv),(c,q,wc)=map(data,parts)
    if min(len(x),len(v),len(c))<32:return None
    prior=float((y.sum()+1)/(len(y)+2))
    mu=x.mean(axis=0);sd=np.maximum(x.std(axis=0),.02)
    a=np.column_stack([np.ones(len(x)),(x-mu)/sd])
    coeff=np.zeros(a.shape[1]);coeff[0]=math.log(prior/(1-prior))
    penalty=np.full(a.shape[1],ridge);penalty[0]=1e-8
    for _ in range(32):
        p=_sigmoid(a@coeff);g=a.T@(p-y)/len(y)+penalty*coeff
        h=(a.T*(p*(1-p)))@a/len(y)+np.diag(penalty)
        step=np.linalg.solve(h,g)
        old=float(np.mean(np.logaddexp(0,a@coeff)-y*(a@coeff))+.5*np.sum(penalty*coeff**2))
        alpha=1.
        while alpha>1e-5:
            nxt=coeff-alpha*step
            loss=float(np.mean(np.logaddexp(0,a@nxt)-y*(a@nxt))+.5*np.sum(penalty*nxt**2))
            if loss<=old+1e-12:break
            alpha*=.5
        coeff=nxt
        if np.linalg.norm(alpha*step)<1e-7:break
    raw=lambda m:_sigmoid(np.column_stack([np.ones(len(m)),(m-mu)/sd])@coeff)
    pv,pc=raw(v),raw(c)
    gain=lambda p,g:1-_brier(p,g)/max(1e-12,_brier(prior,g))
    gv,gc=gain(pv,z),gain(pc,q)
    active=bool(min(gv,gc)>=min_gain and min(len(set(w)),len(set(wv)),len(set(wc)))>=min_worlds
                and 0<y.sum()<len(y))
    bins=[]
    for lo,hi in zip(BINS[:-1],BINS[1:]):
        idx=np.flatnonzero((pc>=lo)&(pc<hi));n=len(idx);ng=len({wc[i] for i in idx})
        m=float(q[idx].mean()) if n else prior
        if n:
            den=1+3.8416/n;mid=(m+3.8416/(2*n))/den
            rad=1.96*math.sqrt(m*(1-m)/n+3.8416/(4*n*n))/den
            lower,upper=max(0.,mid-rad),min(1.,mid+rad)
        else:lower,upper=0.,1.
        bins.append(ReliabilityBin(n,ng,m,lower,upper))
    return AffordanceHead(relation,target,_frozen(mu),_frozen(sd),_frozen(coeff),
                          _frozen(x.min(axis=0)),_frozen(x.max(axis=0)),prior,
                          active,gv,gc,tuple(bins),min_bin,min_worlds)


@dataclass(frozen=True)
class AffordanceBank:
    bank_snapshot: str
    heads: object
    event_ids: frozenset
    worlds: frozenset
    snapshot: str

    @classmethod
    def fit(cls,bank,fit,validate,calibrate,*,min_gain=.04,min_bin=32,min_worlds=4,ridge=.025,
            max_samples=100_000):
        parts=tuple(tuple(s) for s in (fit,validate,calibrate))
        if (not _nonnegative(min_gain) or min_gain>=1 or not _int(min_bin,1)
                or not _int(min_worlds,2) or not _nonnegative(ridge) or ridge<=0
                or not _int(max_samples,1) or sum(map(len,parts))>max_samples
                or not all(parts)):
            raise ValueError("invalid bounded three-way learning configuration")
        seen=set();worlds=set();features=[]
        for part in parts:
            if any(not isinstance(s,AffordanceSample) for s in part):raise ValueError("external affordance samples required")
            pw={s.world for s in part}
            if worlds&pw or any(not _id(w) for w in pw):
                raise ValueError("world-level partition leakage")
            worlds.update(pw)
            rows=defaultdict(list)
            for s in part:
                if (not isinstance(s,AffordanceSample) or s.bank_snapshot!=bank.snapshot or not _id(s.scope)
                        or not 1<=len(s.events)<=4 or len(set(s.events))!=len(s.events)
                        or any(not _id(e) for e in s.events) or set(s.events)&seen
                        or set(s.events)&bank.seen_events or s.available not in (0,1)
                        or s.nominal not in (None,0,1) or s.return3 not in (None,0,1)
                        or (s.available==0 and (s.nominal==1 or s.return3 is not None))):
                    raise ValueError("invalid/replayed/fitting event evidence")
                seen.update(s.events)
                rows[s.relation].append((_features(bank,s.relation,s.source,s.cue),s))
            features.append(rows)
        heads={}
        for r in bank.relations:
            for t in HEADS:
                h=_fit_head(r,t,[p[r] for p in features],min_gain=min_gain,min_bin=min_bin,
                            min_worlds=min_worlds,ridge=ridge)
                if h is not None:heads[r,t]=h
        payload=sha256(repr((bank.snapshot,sorted(seen),sorted(worlds),min_gain,min_bin,min_worlds,ridge)).encode())
        for key,h in sorted(heads.items()):
            payload.update(repr((key,h.prior,h.active,h.validation_gain,h.calibration_gain,h.bins)).encode())
            for a in (h.mean,h.scale,h.coefficients,h.feature_min,h.feature_max):payload.update(a.tobytes())
        return cls(bank.snapshot,MappingProxyType(heads),frozenset(seen),frozenset(worlds),payload.hexdigest())

    def predict(self,bank,relation,source,cue):
        if bank.snapshot!=self.bank_snapshot:raise ValueError("stale operator bank")
        if bank.model(relation) is None:
            return {t:Estimate(None,.5,"unknown_relation") for t in HEADS}
        x=_features(bank,relation,source,cue)
        return {t:self.heads[relation,t].predict(x) if (relation,t) in self.heads
                else Estimate(None,.5,"insufficient_training") for t in HEADS}


@dataclass(frozen=True)
class _RiskLabel:
    node: str
    edges: tuple
    energy: float
    unknown: int
    risk: float
    cost: float
    first: str


class PrequentialGate:
    """Sticky fail-soft risk suspension from newly observed unique edges.

    Scores are fixed before receipt processing. Compare Brier loss of
    supported predictions with the training prior. Repeated observations of
    an edge do not inflate support; a ledger conflict suspends immediately.
    This is a monitored empirical guard, not a guaranteed shift detector.
    """
    def __init__(self,catalog,scores,*,min_edges=16,margin=.05,max_edges=128):
        if not _int(min_edges,1) or not _int(max_edges,min_edges) or not _nonnegative(margin):
            raise ValueError("invalid predictive monitoring budget")
        self.catalog=catalog;self.scores=scores;self.min_edges=min_edges;self.margin=float(margin)
        self.max_edges=max_edges;self._ledger=None;self._processed=0
        self._seen=set();self._deltas=[];self.suspended=False;self.reason=None

    @property
    def support(self):return len(self._deltas)

    @property
    def mean_excess(self):return float(np.mean(self._deltas)) if self._deltas else 0.

    def update(self,ledger):
        if ledger.catalog.scope!=self.catalog.scope:
            raise ValueError("monitor scope mismatch")
        if self._ledger is None:
            self._ledger=ledger
            # A planner attached to pre-existing evidence cannot claim it
            # was issued before observing that history.
            self._processed=len(ledger.receipts)
            self._seen={(r.source,r.relation) for r in ledger.receipts}
            return self.suspended
        if ledger is not self._ledger:raise ValueError("monitor is pinned to one ledger")
        if self.suspended:return True
        receipts=ledger.receipts
        for r in receipts[self._processed:]:
            key=r.source,r.relation
            e=ledger.edge(*key)
            if e is not None and e.status=="conflict":
                self.suspended=True;self.reason="contradictory_evidence";break
            if key in self._seen:continue
            self._seen.add(key)
            if len(self._deltas)>=self.max_edges:
                self.suspended=True;self.reason="monitor_support_budget";break
            pred=self.scores.get(key)
            if pred is None:continue
            name="nominal";q=pred[name]
            target=self.catalog.proposals[key].target
            if q.probability is None or target is None:
                name="available";q=pred[name]
            if q.probability is None:continue
            y=float(r.outcome!="blocked" and (name=="available" or r.destination==target))
            self._deltas.append((q.probability-y)**2-(q.prior-y)**2)
            if len(self._deltas)>=self.min_edges and self.mean_excess>self.margin:
                self.suspended=True;self.reason="prequential_loss_excess";break
        self._processed=len(receipts)
        return self.suspended


class AffordancePlanner(GeometricPlanner):
    """Soft risk costs on unconfirmed arcs, exact receipts always win.

    Caches model estimates for a pinned cue. Negative predictions DO NOT
    remove edges, assert blockage, or override later observations. Unknown
    estimates contribute zero extra cost (recover ordinary RFC-05 search).
    """
    def __init__(self,catalog,model,cue,*,risk_weight=2.,return_weight=0.,max_scores=200_000,cache_entries=8,monitor=True):
        super().__init__(catalog,cache_entries=cache_entries)
        if (model.bank_snapshot!=catalog.bank.snapshot or not _nonnegative(risk_weight)
                or not _nonnegative(return_weight) or not _int(max_scores)
                or len(catalog.proposals)>max_scores):
            raise ValueError("incompatible model or scoring budget")
        self.model=model;self.cue=_cue(cue,catalog.bank.dim)
        self.risk_weight=float(risk_weight);self.return_weight=float(return_weight)
        self.scores=MappingProxyType({k:MappingProxyType(model.predict(catalog.bank,k[1],catalog.anchor(k[0]),self.cue))
                                      for k in catalog.proposals})
        self.score_evaluations=len(self.scores)
        self.score_operator_macs=sum(3*catalog.bank.model(k[1]).operator.macs for k in self.scores)
        self.monitor=PrequentialGate(catalog,self.scores) if monitor else None
        self.risks=MappingProxyType({k:self._risk(v) for k,v in self.scores.items()})

    def _risk(self,e):
        p=e["nominal"].probability
        if p is None:p=e["available"].probability
        q=e["return3"].probability
        # No joint-independence assumption; additive preference, not path
        # success probability. Floor bounds costs in adversarial corners.
        return self.risk_weight*((-math.log(max(.05,p)) if p is not None else 0.)
                                 +self.return_weight*(1.-q if q is not None else 0.))

    def search(self,ledger,start,goal,*,state=None,start_radius=0.,budget=SearchBudget(),
               unknown_penalty=.75,alternatives=2,allow_unknown=True,use_potential=True):
        self._check(ledger);c=self.catalog
        if (start not in c.positions or goal not in c.positions or not _nonnegative(unknown_penalty)
                or not _int(alternatives,1) or not _nonnegative(start_radius)):
            raise ValueError("invalid search parameters")
        state=c.anchor(start) if state is None else np.asarray(state,dtype=float)
        if (state.shape!=(c.bank.dim,) or not np.isfinite(state).all()
                or np.linalg.norm(state-c.anchor(start))>start_radius+c.slack):
            raise ValueError("invalid actual state")
        # Exact compatibility for disabled / unsupported model and confirmed-only.
        if (self.monitor is not None and self.monitor.update(ledger)) or not allow_unknown or not any(self.risks.values()):
            return super().search(ledger,start,goal,state=state,start_radius=start_radius,budget=budget,
                                  unknown_penalty=unknown_penalty,alternatives=alternatives,
                                  allow_unknown=allow_unknown,use_potential=use_potential)
        if start==goal:return SearchResult("already_at_goal",(),0,0,0,False,0,False,0)
        if not budget.max_expansions or not budget.max_generated or not budget.max_steps:
            return SearchResult("budget_exhausted",(),0,0,0,False,0,True,0)
        h,scans,hit=self._potential(ledger,goal,budget.max_potential_scans,use_potential)
        serial=count();heap=[];labels=defaultdict(list)
        def key(s):return (s.node,s.first if alternatives>1 else "")
        def dominates(a,b):
            return (len(a.edges)<=len(b.edges) and a.unknown<=b.unknown
                    and a.energy<=b.energy+1e-12 and a.cost<=b.cost+1e-12)
        def push(s):
            bucket=labels[key(s)]
            if any(dominates(a,s) for a in bucket):return
            labels[key(s)]=[a for a in bucket if not dominates(s,a)]+[s]
            heappush(heap,(s.cost+h.get(s.node,0.),s.cost,len(s.edges),next(serial),s))
        push(_RiskLabel(start,(),0.,0,0.,0.,""))
        expansions=0;generated=1;peak=1;bounded=False;found=[];firsts=set()
        while heap:
            _,_,_,_,s=heappop(heap)
            if not any(a is s for a in labels[key(s)]):continue
            if s.node==goal:
                if s.first not in firsts:found.append(s);firsts.add(s.first)
                if len(found)>=alternatives:break
                continue
            if s.first in firsts or len(s.edges)>=budget.max_steps:continue
            if expansions>=budget.max_expansions:bounded=True;break
            expansions+=1
            for e in self._edges(ledger,s.node,allow_unknown):
                if generated>=budget.max_generated:bounded=True;break
                generated+=1
                unconfirmed=e.evidence!="observed"
                energy=s.energy+c.costs[e.relation];unknown=s.unknown+int(unconfirmed)
                if energy>budget.max_energy or unknown>budget.max_unknown:continue
                risk=s.risk+(self.risks[e.source,e.relation] if unconfirmed else 0.)
                push(_RiskLabel(e.destination,s.edges+(e,),energy,unknown,risk,
                                energy+unknown_penalty*unknown+risk,s.first or e.relation))
                peak=max(peak,len(heap))
            if bounded:break
        out=[];spent=0
        for s in sorted(found,key=lambda z:(z.cost,len(z.edges),tuple(e.relation for e in z.edges))):
            i=integrate_path(c,state,start_radius,s.edges,max(0,budget.max_integration_macs-spent))
            spent+=i.macs
            out.append(PathHypothesis(s.edges,s.cost,s.energy,s.unknown,i,
                                      "evidence_path" if s.unknown==0 else "geometric_candidate",
                                      c.scope,ledger.version))
        return SearchResult("plan" if out else ("budget_exhausted" if bounded else "no_candidate"),
                            tuple(out),expansions,generated,scans,hit,spent,bounded,peak)
