"""Target-free ASAP runtime contract. Native action callbacks must be qualified separately.
No answer labels, token IDs, hidden role labels or mutable model objects enter decide().
The fit interface accepts only observed paired delta quality measured outside inference.
"""
from dataclasses import dataclass
from enum import Enum
import numpy as np

class Operation(str,Enum):
    HKB_EXPAND='hkb_expand'; NEAR_ATTRACTORS='near_attractors'; ROLE_LINKS='role_links'
    ALT_PATH='alt_path'; CA3_RULES='ca3_rules'; FACT_CHECK='fact_check'
OPS=tuple(Operation)

def _frozen(x,n):
    a=np.asarray(x,dtype=np.float64)
    if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('invalid observation')
    return np.frombuffer(a.tobytes(),dtype=np.float64)

@dataclass(frozen=True)
class Observation:
    owner: str
    query: str
    receipt: str
    parent: str|None
    depth: int
    # Registered, independently measured (not estimated from target):
    # attractor conflict, novelty, role ambiguity, path ambiguity,
    # context inconsistency, local factual inconsistency, instability.
    diagnostics: np.ndarray
    chemistry: np.ndarray # normalized DA, NE, HT, ATP, only compute price
    def __post_init__(self):
        if not self.owner or not self.query or not self.receipt or type(self.depth) is not int or not 1<=self.depth<=3:raise ValueError('identity/depth')
        if (self.depth==1)!=(self.parent is None):raise ValueError('invalid parent')
        object.__setattr__(self,'diagnostics',_frozen(self.diagnostics,7))
        c=_frozen(self.chemistry,4)
        if np.any((c<0)|(c>1)):raise ValueError('unqualified chemistry')
        object.__setattr__(self,'chemistry',c)

@dataclass(frozen=True)
class Cost:
    ticks: int
    work: int
    def __post_init__(self):
        if type(self.ticks) is not int or type(self.work) is not int or self.ticks<=0 or self.work<=0:raise ValueError('positive measured work budget required')

@dataclass(frozen=True)
class Outcome:
    # FIT-only independent observed quality change, never supplied to decide.
    obs: Observation
    operation: Operation
    gain: float
    cost: Cost
    source: str

@dataclass(frozen=True)
class Decision:
    action: Operation|None
    utility: float
    price: float
    reason: str

class Controller:
    def __init__(self, models, support, *, price=0., z=1.96, cost_tick=.015,cost_work=0.):
        self.models=models;self.support=support;self.qualified=frozenset();self.fit_sources=frozenset();self.price=float(price);self.z=float(z);self.cost_tick=float(cost_tick);self.cost_work=float(cost_work)
    @staticmethod
    def x(obs):return np.r_[1.,obs.diagnostics,obs.depth-1]
    @classmethod
    def fit(cls,rows,*,min_sources=3,min_rows=12,ridge=1.,**kwargs):
        models={};support={}
        for op in OPS:
            r=[v for v in rows if v.operation==op]
            if len(r)<min_rows or len({v.source for v in r})<min_sources:continue
            X=np.stack([cls.x(v.obs) for v in r]); y=np.asarray([v.gain for v in r])
            if not np.isfinite(y).all():raise ValueError('invalid observed utility')
            # Keep chemistry out of the objective quality model.
            A=X.T@X+ridge*np.eye(X.shape[1]); A[0,0]-=.999*ridge
            inv=np.linalg.inv(A); w=inv@X.T@y
            residual=y-X@w; sigma=float(np.sqrt(np.mean(residual**2)))
            models[op]=(w,inv,sigma);support[op]=(len(r),len({v.source for v in r}))
        obj=cls(models,support,**kwargs);obj.fit_sources=frozenset(v.source for v in rows);return obj
    def quality(self,obs,op):
        w,inv,sigma=self.models[op];x=self.x(obs)
        # Diagnostic lower confidence bound, not a distribution-free guarantee.
        return float(x@w-self.z*sigma*np.sqrt(max(0.,x@inv@x)))
    def calibrate(self,rows,*,min_sources=2,min_rows=8):
        """Independent CAL: no policy adapts on held; require positive net gain per source.
        A diagnostic threshold, not a population-confidence guarantee.
        """
        if self.fit_sources & {v.source for v in rows}:raise ValueError('FIT/CAL source overlap')
        qualified=set()
        for op in self.models:
            r=[v for v in rows if v.operation==op]
            sources={v.source for v in r}
            if len(r)<min_rows or len(sources)<min_sources:continue
            groups=[[v.gain-self.cost_tick*v.cost.ticks-self.cost_work*v.cost.work for v in r if v.source==src] for src in sources]
            if all(np.isfinite(g).all() and np.mean(g)>0 for g in groups):qualified.add(op)
        self.qualified=frozenset(qualified)
        return self.qualified
    def decide(self,obs,available,remaining,*,chemical=True):
        if obs.depth>=3:return Decision(None,0.,self.price,'depth_limit')
        # ATP constrains admissibility; DA/NE/HT adjust spending threshold only.
        da,ne,ht,atp=obs.chemistry
        price=self.price+(.12*(1-atp)+.12*ht-.10*da-.07*ne if chemical else 0.)
        viable=[]
        for op,cost in available.items():
            if op not in self.qualified or cost.ticks>remaining.ticks or cost.work>remaining.work:continue
            if chemical and atp<.1:continue
            utility=self.quality(obs,op)-self.cost_tick*cost.ticks-self.cost_work*cost.work
            viable.append((utility,op))
        if not viable:return Decision(None,0.,price,'no_qualified_affordable_action')
        utility,op=max(viable,key=lambda row:(row[0],-OPS.index(row[1])))
        return Decision(op if utility>price else None,utility,price,'qualified' if utility>price else 'insufficient_expected_gain')

class Chain:
    """One query/owner; caller provides native receipts and measured actual cost."""
    def __init__(self,first,budget):
        if first.depth!=1:raise ValueError('first physical observation required')
        self.history=[first];self.actions=[];self.ticks=budget.ticks;self.work=budget.work
    def accept(self,decision,receipt,actual):
        old=self.history[-1]
        if decision.action is None:raise ValueError('stop is not an acquisition')
        if (receipt.owner,receipt.query,receipt.parent,receipt.depth)!=(old.owner,old.query,old.receipt,old.depth+1):raise ValueError('foreign or noncausal receipt')
        if receipt.receipt in {o.receipt for o in self.history}:raise ValueError('duplicate evidence receipt')
        if actual.ticks>self.ticks or actual.work>self.work:raise ValueError('executed budget violation')
        self.ticks-=actual.ticks;self.work-=actual.work;self.history.append(receipt);self.actions.append(decision.action)
