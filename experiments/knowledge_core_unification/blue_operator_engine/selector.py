"""Experimental causal online selector for decoupled C+B+ZAP.

The action precedes its observation. No answer/token/label parameter is
accepted by choose(). Only a bounded, scalar observed outcome is accepted
by observe(); no inference-only call creates a training ticket.
The plans' costs are declared work units, not joules or physical ticks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable
import numpy as np


@dataclass(frozen=True)
class Plan:
    name: str
    cost: float

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or not math.isfinite(self.cost) or self.cost <= 0:
            raise ValueError("plan must have a unique nonempty name and finite positive cost")


@dataclass(frozen=True)
class Choice:
    name: str
    cost: float
    uncertainty: float
    expected_success: float
    token: int | None
    # Public read-only metadata; update uses privately retained features.
    eligible: tuple[str, ...]
    _owner: object = field(repr=False, compare=False)


class OperatorSelector:
    """Budget-constrained linear contextual bandit with delayed feedback.

    Per-plan regularized inverse Gram matrices and reward sufficient
    statistics permit O(d²) rank-one updates without retaining history
    or replaying old query/answer examples. A context can contain measured
    state but must not be constructed from the expected answer; this is a
    caller contract deliberately separate from the learner API.

    For selection-only sham, cyclically reassign learned utilities among
    eligible plans; state starts from the same prior and updates chosen
    actions with the same feedback interface. A static selector instead
    ignores posterior/context and takes a predeclared plan (or first
    eligible plan). Use explicit independent calibration for strong fixed.
    """

    def __init__(
        self, plans: Iterable[Plan], *, input_dim: int = 64,
        context_dim: int = 0, seed: int = 0, exploration: float = .65,
        cost_weight: float = .02, regularization: float = 1.,
        max_pending: int = 256, sketch_dim: int | None = None, covariance: str = "full",
    ):
        self.plans = tuple(plans)
        if not self.plans or len({p.name for p in self.plans}) != len(self.plans):
            raise ValueError("plans must be nonempty and uniquely named")
        if not all(isinstance(p, Plan) for p in self.plans):
            raise TypeError("expected Plan instances")
        if input_dim < 1 or context_dim < 0 or max_pending < 1:
            raise ValueError("invalid dimensions or pending limit")
        if not np.isfinite([exploration, cost_weight, regularization]).all() or min(exploration, cost_weight) < 0 or regularization <= 0:
            raise ValueError("invalid selector hyperparameters")
        self.input_dim = int(input_dim)
        self.context_dim = int(context_dim)
        if sketch_dim is not None and not 1<=sketch_dim<=self.input_dim:
            raise ValueError("invalid selector sketch width")
        self.sketch_dim=self.input_dim if sketch_dim is None else int(sketch_dim)
        rng=np.random.default_rng(seed)
        self._hash=rng.integers(0,self.sketch_dim,size=self.input_dim) if self.sketch_dim<self.input_dim else np.arange(self.input_dim)
        self._sign=rng.choice((-1.,1.),size=self.input_dim) if self.sketch_dim<self.input_dim else np.ones(self.input_dim)
        self.dimension = self.sketch_dim + self.context_dim + 5
        self.exploration = float(exploration)
        self.cost_weight = float(cost_weight)
        self.regularization = float(regularization)
        self.max_pending = int(max_pending)
        self._owner = object()
        self._next_token = 0
        self._pending = {}
        if covariance not in ("full","diagonal"):
            raise ValueError("invalid covariance")
        self.covariance=covariance
        self._inverse = np.repeat((np.eye(self.dimension)/self.regularization)[None],len(self.plans),axis=0) if covariance=="full" else np.full((len(self.plans),self.dimension),1./self.regularization)
        self._b = np.zeros((len(self.plans),self.dimension))
        self._n = np.zeros(len(self.plans), dtype=np.int64)
        self._total_cost = np.zeros(len(self.plans))
        self._order = rng.permutation(len(self.plans))
        self._mean_weights=np.zeros_like(self._b)
        self._name_to_index = {p.name:i for i,p in enumerate(self.plans)}
        self._costs=np.array([p.cost for p in self.plans]);self._costs.setflags(write=False)
        self._norm_cost=self._costs/max(self._costs.max(),1.)

    def features(self, h, *, context=(), atp=1., ado=0., history=0.):
        """Bounded observed feature map. Read-only input; state is not rewritten."""
        h = np.asarray(h, dtype=np.float64)
        c = np.asarray(context, dtype=np.float64)
        if h.shape != (self.input_dim,) or c.shape != (self.context_dim,):
            raise ValueError("invalid h or context shape")
        if not np.isfinite(h).all() or not np.isfinite(c).all() or not np.isfinite([atp,ado,history]).all():
            raise ValueError("nonfinite observed state")
        if atp < 0 or ado < 0 or not 0 <= history <= 1:
            raise ValueError("invalid chemistry or observed history")
        # Scale blocks to at most unit L2. Norm is separately observed.
        norm = np.linalg.norm(h)
        if not math.isfinite(norm):
            raise ValueError("h norm overflow")
        h_scaled = h/max(norm,1.)
        if self.sketch_dim<self.input_dim:
            h_scaled=np.bincount(self._hash,weights=h_scaled*self._sign,minlength=self.sketch_dim)
            h_scaled/=max(np.linalg.norm(h_scaled),1.)
        c_norm=np.linalg.norm(c)
        if not math.isfinite(c_norm):
            raise ValueError("context norm overflow")
        c_scaled = c/max(c_norm,1.)
        deficit = min(1., max(0., 1.-atp+ado))
        return np.r_[h_scaled,c_scaled,1.,min(float(atp),2.)/2.,min(float(ado),2.)/2.,float(history),deficit]

    def _statistics(self, x):
        means = .5 + self._mean_weights@x
        variances = np.einsum("i,aij,j->a",x,self._inverse,x) if self.covariance=="full" else self._inverse@(x*x)
        return means, np.sqrt(np.maximum(variances,0.))

    def choose(self, h, *, context=(), atp=1., ado=0., history=0.,
               budget=math.inf, explore=True, mode="adaptive", fixed=None, allowed_plans=None):
        """Select only from affordable actions. explore=False never mutates state.

        explore controls both UCB and receipt tracking. A caller seeking to
        update a deterministic greedy policy can set exploration=0 at init
        while leaving explore=True. 'sham' permutes only among affordable
        actions, never invents or changes resource costs.
        """
        if mode not in ("adaptive","sham","fixed"):
            raise ValueError("invalid mode")
        budget = float(budget)
        if budget < 0 or math.isnan(budget):
            raise ValueError("invalid budget")
        x=self.features(h,context=context,atp=atp,ado=ado,history=history)
        costs=self._costs
        eligible_mask=costs<=budget
        if allowed_plans is not None:
            allowed=frozenset(allowed_plans)
            if not allowed<=self._name_to_index.keys():raise ValueError("unknown allowed plan")
            eligible_mask=eligible_mask & np.array([p.name in allowed for p in self.plans])
        eligible=np.flatnonzero(eligible_mask)
        if not len(eligible):
            raise ValueError("no affordable plan")
        if explore:
            mean,sigma=self._statistics(x)
        else:
            mean=.5+self._mean_weights@x
            sigma=None
        if mode=="fixed":
            if fixed is not None and fixed not in self._name_to_index:
                raise ValueError("unknown fixed plan")
            i=self._name_to_index.get(fixed,-1)
            if i not in eligible:
                i=int(eligible[np.argmin(costs[eligible])])
        else:
            uncertainty = self.exploration*sigma if explore else 0
            # At equal success, prefer lower-cost action in deficit. Resource
            # budget remains hard independent of this preference.
            norm_cost=self._norm_cost
            deficit=x[-1]
            utility=np.clip(mean,0.,1.)+uncertainty-self.cost_weight*(1.+deficit)*norm_cost
            if mode=="sham":
                # Deterministic cyclic derangement of posterior utilities,
                # not of the cost or physical operator itself.
                shuffled=np.roll((np.clip(mean,0.,1.)+uncertainty)[eligible],1)
                utility[eligible]=shuffled-self.cost_weight*(1.+deficit)*norm_cost[eligible]
            # Deterministic seed-tie-break, no access to labels.
            tie_order=self._order[eligible_mask[self._order]]
            i=int(tie_order[np.argmax(utility[tie_order])])
        token=None
        if explore:
            if len(self._pending)>=self.max_pending:
                raise RuntimeError("observation queue full")
            token=self._next_token
            self._next_token+=1
            self._pending[token]=(i,x.copy())
        chosen_sigma=float(sigma[i]) if sigma is not None else float(np.sqrt(max(0.,x@self._inverse[i]@x if self.covariance=="full" else self._inverse[i]@(x*x))))
        return Choice(self.plans[i].name,float(costs[i]),chosen_sigma,float(np.clip(mean[i],0.,1.)),token,
                      tuple(self.plans[j].name for j in eligible),self._owner)

    def observe(self, choice:Choice, *, success:float, realized_cost=None):
        """A single observed reward for an authentic outstanding selection.

        Reward is centered at .5 to express an uninformative prior. Cost
        measurement is tracked separately; no hidden target/replay. Unless
        observed cost and reward are valid, the receipt remains pending.
        """
        if not isinstance(choice,Choice) or choice._owner is not self._owner or choice.token not in self._pending:
            raise ValueError("foreign, stale, or inference-only receipt")
        i,x=self._pending[choice.token]
        if choice.name!=self.plans[i].name or choice.cost!=self.plans[i].cost:
            raise ValueError("receipt mismatch")
        if realized_cost is None:
            realized_cost=choice.cost
        if not np.isfinite([success,realized_cost]).all() or not 0 <= success <= 1 or realized_cost < 0:
            raise ValueError("observed success/cost outside domain")
        a=self._inverse[i]
        if self.covariance=="full":
            ax=a@x
            updated=a-np.outer(ax,ax)/(1.+x@ax)
            self._inverse[i]=.5*(updated+updated.T)  # roundoff only
            self._b[i]+=x*(float(success)-.5)
            self._mean_weights[i]=self._inverse[i]@self._b[i]
        else:
            # Diagonal uncertainty is deliberately approximate; preserve
            # full feature interactions in the learned linear predictor
            # via online normalized LMS rather than pretending inverse
            # diagonal covariance is an exact batch ridge solution.
            self._inverse[i]=1./(1./a+x*x)
            residual=float(success)-.5-self._mean_weights[i]@x
            eta=.8/(1.+float(self._n[i])/64.)
            self._mean_weights[i]+=eta*residual*x/(1.+x@x)
        self._n[i]+=1
        self._total_cost[i]+=float(realized_cost)
        del self._pending[choice.token]

    def abandon(self,choice:Choice):
        """Discard an unobservable action without fabricating a feedback signal."""
        if not isinstance(choice,Choice) or choice._owner is not self._owner or choice.token not in self._pending:
            raise ValueError("foreign, stale, or inference-only receipt")
        i,_=self._pending[choice.token]
        if choice.name!=self.plans[i].name or choice.cost!=self.plans[i].cost:
            raise ValueError("receipt mismatch")
        del self._pending[choice.token]

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self._inverse,self._b,self._n,self._total_cost,self._order,self._mean_weights,self._hash,self._sign,self._costs,self._norm_cost))

    def summary(self):
        return {"counts":dict(zip(self._name_to_index,map(int,self._n))),
                "cost":dict(zip(self._name_to_index,map(float,self._total_cost))),
                "pending":len(self._pending),"bytes":self.nbytes,
                "feature_dim":self.dimension,"covariance":self.covariance}


class LocalOperatorSelector:
    """Bounded context-local bandit with hierarchical success priors.

    The context pattern is observed independently of outcome. Known contexts
    use local posterior counts, unknown fall back to global observed counts.
    Only selection during exploration can create a chart; inference never
    allocates, changes a prototype or changes accumulated knowledge. Charts
    are append-only until capacity, so new contexts cannot evict old ones.
    No expected answer is used for partitioning or choosing a route.
    """
    def __init__(self,plans,*,input_dim=64,context_dim=16,seed=0,
                 exploration=.8,cost_weight=.02,capacity=32,similarity=.85,
                 prior_strength=2.,max_pending=256):
        self.plans=tuple(plans)
        if not self.plans or not all(isinstance(p,Plan) for p in self.plans) or len({p.name for p in self.plans})!=len(self.plans):
            raise ValueError("plans must be unique")
        if min(input_dim,context_dim,capacity,max_pending)<1 or not np.isfinite([exploration,cost_weight,similarity,prior_strength]).all() or min(exploration,cost_weight)<0 or not 0<=similarity<=1 or prior_strength<=0:
            raise ValueError("invalid contextual selector settings")
        self.input_dim=input_dim;self.context_dim=context_dim;self.capacity=capacity;self.similarity=similarity
        self.exploration=exploration;self.cost_weight=cost_weight;self.prior_strength=prior_strength;self.max_pending=max_pending
        self._owner=object();self._next_token=0;self._pending={}
        self._names={p.name:i for i,p in enumerate(self.plans)}
        self._order=np.random.default_rng(seed).permutation(len(self.plans))
        self._prototype=np.zeros((capacity,context_dim),dtype=np.float64)
        self._n=np.zeros((capacity+1,len(self.plans)),dtype=np.int64)
        self._reward=np.zeros_like(self._n,dtype=np.float64)
        self._cost=np.zeros(len(self.plans),dtype=np.float64)
        self._size=0

    def choose(self,h,*,context=(),atp=1.,ado=0.,history=0.,
               budget=math.inf,explore=True,mode="adaptive",fixed=None,allowed_plans=None):
        h=np.asarray(h,dtype=float); c=np.asarray(context,dtype=float)
        if h.shape!=(self.input_dim,) or c.shape!=(self.context_dim,) or not np.isfinite(h).all() or not np.isfinite(c).all():
            raise ValueError("invalid observation")
        norm=np.linalg.norm(c)
        budget=float(budget)
        if not np.isfinite([norm,atp,ado,history]).all() or atp<0 or ado<0 or not 0<=history<=1 or math.isnan(budget) or budget<0:
            raise ValueError("invalid observed state or budget")
        if mode not in ("adaptive","sham","fixed"):
            raise ValueError("invalid mode")
        if explore and len(self._pending)>=self.max_pending:
            raise RuntimeError("observation queue full")
        costs=np.array([p.cost for p in self.plans]);eligible_mask=costs<=budget
        if allowed_plans is not None:
            allowed=frozenset(allowed_plans)
            if not allowed<=self._names.keys():raise ValueError("unknown allowed plan")
            eligible_mask=eligible_mask & np.array([p.name in allowed for p in self.plans])
        eligible=np.flatnonzero(eligible_mask)
        if not len(eligible):raise ValueError("no affordable plan")
        if mode=="fixed" and fixed is not None and fixed not in self._names:raise ValueError("unknown plan")
        chart=0
        if norm>0.:
            v=c/norm
            if self._size:
                sims=self._prototype[:self._size]@v
                j=int(np.argmax(sims))
                if sims[j]>=self.similarity:chart=j+1
            if not chart and explore and self._size<self.capacity:
                self._prototype[self._size]=v
                self._size+=1
                chart=self._size
        global_n=self._n[0]
        if chart:
            n=self._n[chart]
            # Other charts contribute a prior, excluding current chart so
            # local outcomes are not counted twice. Prior shrinkage capped.
            prior=(self._reward[0]-self._reward[chart]+1.)/(global_n-n+2.)
            mean=(self._reward[chart]+self.prior_strength*prior)/(n+self.prior_strength)
        else:
            n=global_n
            mean=(self._reward[0]+1.)/(n+2.)
        sigma=1./np.sqrt(n+self.prior_strength)
        deficit=min(1.,max(0.,1.-float(atp)+float(ado)))
        # Observable history modulates exploration only. Resource deficit
        # can reduce exploratory budget pressure, but hard cap always wins.
        e=self.exploration*(1.-.5*deficit)*(1.25-.5*float(history)) if explore else 0.
        util=mean+e*sigma
        if mode=="sham":
            util=util.copy();util[eligible]=np.roll(util[eligible],1)
        util=util-self.cost_weight*(1.+deficit)*costs/max(1.,costs.max())
        if mode=="fixed":
            i=self._names.get(fixed,-1)
            if i not in eligible:i=int(eligible[np.argmin(costs[eligible])])
        else:
            i=max((int(j) for j in self._order if j in eligible),key=lambda j:float(util[j]))
        token=None
        if explore:
            token=self._next_token;self._next_token+=1;self._pending[token]=(i,chart)
        return Choice(self.plans[i].name,float(costs[i]),float(sigma[i]),float(mean[i]),token,tuple(self.plans[j].name for j in eligible),self._owner)

    def observe(self,choice,*,success,realized_cost=None):
        if not isinstance(choice,Choice) or choice._owner is not self._owner or choice.token not in self._pending:
            raise ValueError("foreign, stale, or inference-only receipt")
        i,chart=self._pending[choice.token]
        if choice.name!=self.plans[i].name or choice.cost!=self.plans[i].cost:raise ValueError("receipt mismatch")
        if realized_cost is None:realized_cost=choice.cost
        if not np.isfinite([success,realized_cost]).all() or not 0<=success<=1 or realized_cost<0:
            raise ValueError("invalid observed feedback")
        self._n[0,i]+=1;self._reward[0,i]+=float(success)
        if chart:
            self._n[chart,i]+=1;self._reward[chart,i]+=float(success)
        self._cost[i]+=realized_cost;del self._pending[choice.token]

    def abandon(self,choice):
        if not isinstance(choice,Choice) or choice._owner is not self._owner or choice.token not in self._pending:
            raise ValueError("foreign, stale, or inference-only receipt")
        i,_=self._pending[choice.token]
        if choice.name!=self.plans[i].name or choice.cost!=self.plans[i].cost:
            raise ValueError("receipt mismatch")
        del self._pending[choice.token]

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self._n,self._reward,self._cost,self._prototype,self._order))

    def summary(self):
        return {"counts":dict(zip(self._names,map(int,self._n[0]))),
                "cost":dict(zip(self._names,map(float,self._cost))),
                "pending":len(self._pending),"bytes":self.nbytes,
                "charts":self._size,"chart_counts":self._n[1:self._size+1].tolist()}
