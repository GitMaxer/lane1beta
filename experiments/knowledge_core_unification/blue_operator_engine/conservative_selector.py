"""Experimental, baseline-backed operator arbitration.

The static baseline is declared by the caller using observed context or
calibration only. The adaptive route sees delayed outcomes of its own
actions and no target ID. It may decline to change a qualified baseline.
No inference mutation; bounded append-only local charts, finite recency.
Confidence intervals are a support heuristic under adaptive sampling,
not a statistical safety guarantee.
"""
from __future__ import annotations
from dataclasses import dataclass,field
import math
import numpy as np
from .selector import Plan

@dataclass(frozen=True)
class ConservativeChoice:
    name:str
    cost:float
    baseline:str
    reason:str
    chart:int
    token:int|None
    lower:float
    baseline_upper:float
    eligible:tuple[str,...]
    _owner:object=field(repr=False,compare=False)

def wilson(success,n,z=1.28):
    """Wilson interval heuristic for bounded observational success."""
    if n<=0:return 0.,1.
    p=float(np.clip(success/n,0.,1.));q=z*z/n
    center=(p+q/2)/(1+q)
    width=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+q)
    return max(0.,center-width),min(1.,center+width)

class BaselineBackedSelector:
    def __init__(self,plans,*,input_dim=64,context_dim=16,seed=0,
                 capacity=32,similarity=.86,window=24,min_support=4,
                 margin=.03,z=1.28,probe_every=3,drift_every=2,
                 drift_threshold=.30,max_pending=128,adaptive_probes=False,sentinel_every=12):
        self.plans=tuple(plans)
        if not self.plans or not all(isinstance(p,Plan) for p in self.plans) or len({p.name for p in self.plans})!=len(self.plans):
            raise ValueError("unique plans required")
        if min(input_dim,context_dim,capacity,window,min_support,probe_every,drift_every,max_pending,sentinel_every)<1 or min_support>window or probe_every<2 or drift_every<2:
            raise ValueError("invalid bounded selector parameters")
        if not np.isfinite([similarity,margin,z,drift_threshold]).all() or not 0<=similarity<=1 or not 0<=margin<=1 or z<0 or not 0<=drift_threshold<=1:
            raise ValueError("invalid support parameters")
        self.input_dim=int(input_dim);self.context_dim=int(context_dim);self.capacity=int(capacity)
        self.similarity=float(similarity);self.window=int(window);self.min_support=int(min_support)
        self.margin=float(margin);self.z=float(z);self.probe_every=int(probe_every);self.drift_every=int(drift_every)
        self.drift_threshold=float(drift_threshold);self.max_pending=int(max_pending)
        self.adaptive_probes=bool(adaptive_probes);self.sentinel_every=max(int(sentinel_every),self.probe_every)
        n=len(self.plans)
        self._owner=object();self._next=0;self._pending={}
        self._names={p.name:i for i,p in enumerate(self.plans)}
        self._costs=np.array([p.cost for p in self.plans])
        self._order=np.random.default_rng(seed).permutation(n)
        self._size=0
        self._prototype=np.zeros((capacity,context_dim),dtype=np.float64)
        self._baseline=np.full(capacity,-1,dtype=np.int64)
        self._eligible=np.zeros((capacity,n),dtype=bool)
        self._history=np.zeros((capacity,n,window),dtype=np.float32)
        self._filled=np.zeros((capacity,n),dtype=np.int32)
        self._write=np.zeros((capacity,n),dtype=np.int32)
        self._totals=np.zeros((capacity,n),dtype=np.int64)
        self._last_observed=np.full((capacity,n),-1,dtype=np.int64)
        self._decisions=np.zeros(capacity,dtype=np.int64)
        self._probes=np.zeros(capacity,dtype=np.int64)
        self._cost=np.zeros(n,dtype=np.float64)
        self._observed=np.zeros(n,dtype=np.int64)
        self._unobserved=np.zeros(n,dtype=np.int64)
        self._reasons={}

    def _chart(self,c,b,eligible,create):
        """Charts are pinned by context, baseline and affordable menu.

        A changed baseline is new evidence authority, not a way to inherit
        previously observed advantages under a different comparator.
        """
        norm=np.linalg.norm(c)
        if not math.isfinite(norm) or norm<=1e-12:return -1
        v=c/norm
        if self._size:
            matches=(self._baseline[:self._size]==b)&np.all(self._eligible[:self._size]==eligible,axis=1)
            if np.any(matches):
                similarities=self._prototype[:self._size]@v
                j=int(np.argmax(np.where(matches,similarities,-np.inf)))
                if matches[j] and similarities[j]>=self.similarity:return j
        if create and self._size<self.capacity:
            i=self._size;self._size+=1
            self._prototype[i]=v;self._baseline[i]=b;self._eligible[i]=eligible
            return i
        return -1

    def _values(self,c,i):
        n=int(self._filled[c,i])
        if n<self.window:return self._history[c,i,:n].astype(float)
        j=self._write[c,i]
        return np.r_[self._history[c,i,j:],self._history[c,i,:j]].astype(float)

    def _drift(self,c,b):
        x=self._values(c,b);m=len(x)//2
        k=max(2,self.min_support//2)
        return bool(m>=k and len(x)-m>=k and np.mean(x[:m])-np.mean(x[m:])>=self.drift_threshold)

    def _intervals(self,c,b,eligible,sham):
        n=len(self.plans); intervals=[(0.,1.)]*n;support=np.zeros(n,int)
        drift=self._drift(c,b)
        for i in np.flatnonzero(eligible):
            x=self._values(c,i)
            # If baseline observations deteriorate, compare recent evidence.
            # Only this same observed context is discounted; unrelated charts
            # remain unchanged. Asynchronous older challenger receipts may be
            # stale, so recent sample truncation is NOT proof of current causal
            # stationarity.
            if drift:
                x=x[-max(self.min_support,self.window//2):]
            support[i]=len(x);intervals[i]=wilson(float(x.sum()),len(x),self.z)
        other=np.flatnonzero(eligible&(np.arange(n)!=b))
        if sham and len(other)>1:
            old=intervals.copy();old_support=support.copy()
            for a,j in zip(other,np.roll(other,1)):
                intervals[a]=old[j];support[a]=old_support[j]
        return intervals,support,drift

    def choose(self,h,*,context,baseline,atp=1.,ado=0.,history=0.,
               budget=math.inf,explore=True,mode="conservative"):
        """Request before outcome. Declared baseline must itself be affordable."""
        h=np.asarray(h,dtype=float); c=np.asarray(context,dtype=float);budget=float(budget)
        if h.shape!=(self.input_dim,) or c.shape!=(self.context_dim,) or not np.isfinite(h).all() or not np.isfinite(c).all():
            raise ValueError("invalid observed feature")
        if baseline not in self._names or mode not in ("conservative","sham","baseline"):
            raise ValueError("invalid baseline or mode")
        if not np.isfinite([atp,ado,history]).all() or atp<0 or ado<0 or not 0<=history<=1 or math.isnan(budget) or budget<0:
            raise ValueError("invalid observed state or budget")
        if explore and len(self._pending)>=self.max_pending:raise RuntimeError("observation queue full")
        b=self._names[baseline]
        eligible=self._costs<=budget
        if not eligible[b]:raise ValueError("baseline must meet declared budget")
        chart=self._chart(c,b,eligible,explore)
        selected=b;reason="baseline_unknown";lower=0.;upper=1.
        if chart>=0:
            intervals,n,drift=self._intervals(chart,b,eligible,mode=="sham")
            upper=intervals[b][1]
            other=[int(i) for i in self._order if eligible[i] and i!=b]
            # Evidence gate accounts for observed chemistry and costs; an
            # expensive challenger needs extra advantage under deficit.
            deficit=min(1.,max(0.,1.-float(atp)+float(ado)))
            def penalty(i):return .05*deficit*max(0.,self._costs[i]-self._costs[b])/max(1.,self._costs.max())
            qualified=[i for i in other if n[i]>=self.min_support and n[b]>=self.min_support
                       and intervals[i][0]>upper+self.margin+penalty(i)]
            reason="baseline_supported" if n[b]>=self.min_support else "baseline_collect"
            if mode!="baseline" and qualified:
                selected=max(qualified,key=lambda i:intervals[i][0]-penalty(i))
                reason="qualified_shift" if drift else "qualified"
            # Bounded probes, judged independently of held-out tasks. Keep
            # both baseline and challenger observations current after drift;
            # sample least supported challenger, not label-informed oracle.
            interval=self.drift_every if drift else self.probe_every
            if self.adaptive_probes and not drift and other:
                # Evidence-backed incumbent avoids repeated expensive probes
                # after a decisive result, but bounded sentinel checks remain.
                all_supported=n[b]>=self.min_support and all(n[i]>=self.min_support for i in other)
                incumbent=selected
                rivals=[i for i in np.flatnonzero(eligible) if i!=incumbent]
                dominant=all_supported and all(intervals[incumbent][0]>intervals[j][1]+self.margin for j in rivals)
                if dominant:interval=self.sentinel_every
            if (mode!="baseline" and explore and other and n[b]>=self.min_support
                and self._decisions[chart]%interval==interval-1):
                selected=min(other,key=lambda i:((self._last_observed[chart,i] if drift else n[i]),
                                                  self._last_observed[chart,i],-intervals[i][1]+penalty(i)))
                reason="probe_drift" if drift else "probe"
            elif (mode!="baseline" and explore and qualified and
                  self._decisions[chart]%(2*self.probe_every)==0):
                # Prevent a qualified route from permanently starving the
                # reference observations. Same chart, bounded cadence.
                selected=b;reason="baseline_refresh"
            lower=intervals[selected][0]
        token=None
        if explore:
            token=self._next;self._next+=1
            self._pending[token]=(selected,chart,b)
            if chart>=0:
                self._decisions[chart]+=1
                if reason.startswith("probe"):self._probes[chart]+=1
            self._reasons[reason]=self._reasons.get(reason,0)+1
        return ConservativeChoice(self.plans[selected].name,float(self._costs[selected]),baseline,reason,
                                  chart,token,float(lower),float(upper),tuple(self.plans[i].name for i in np.flatnonzero(eligible)),self._owner)

    def _receipt(self,q):
        if not isinstance(q,ConservativeChoice) or q._owner is not self._owner or q.token not in self._pending:
            raise ValueError("foreign, stale or inference-only receipt")
        i,c,b=self._pending[q.token]
        if q.name!=self.plans[i].name or q.baseline!=self.plans[b].name or q.chart!=c or q.cost!=self._costs[i]:
            raise ValueError("receipt mismatch")
        return i,c

    def observe(self,q,*,success,realized_cost=None):
        i,c=self._receipt(q)
        if realized_cost is None:realized_cost=q.cost
        if not np.isfinite([success,realized_cost]).all() or not 0<=success<=1 or realized_cost<0:
            raise ValueError("invalid observed outcome")
        if c>=0:
            j=int(self._write[c,i]);self._history[c,i,j]=success
            self._write[c,i]=(j+1)%self.window
            self._filled[c,i]=min(self.window,self._filled[c,i]+1)
            self._totals[c,i]+=1
            self._last_observed[c,i]=self._decisions[c]
        self._observed[i]+=1;self._cost[i]+=realized_cost
        del self._pending[q.token]

    def abandon(self,q):
        i,_=self._receipt(q);self._unobserved[i]+=1;del self._pending[q.token]

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self._costs,self._order,self._prototype,self._baseline,self._eligible,
                   self._history,self._filled,self._write,self._totals,self._last_observed,self._decisions,self._probes,self._cost,self._observed,self._unobserved))

    def summary(self):
        n=self._size
        return dict(charts=n,observation_counts=dict(zip(self._names,map(int,self._observed))),
                    unobserved=dict(zip(self._names,map(int,self._unobserved))),
                    cost=dict(zip(self._names,map(float,self._cost))),pending=len(self._pending),
                    decision_counts=self._decisions[:n].tolist(),probe_counts=self._probes[:n].tolist(),
                    supports=self._filled[:n].tolist(),lifetime_counts=self._totals[:n].tolist(),
                    reason_counts=self._reasons.copy(),bytes=self.nbytes)
