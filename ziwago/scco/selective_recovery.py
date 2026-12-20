"""I-30: bounded selection of one sensory segment; no second class decoder.
A driver must expose cue positions and execute the chosen action. Training
uses completed counterfactual outcomes; live decisions use only telemetry.
"""
from dataclasses import dataclass
import numpy as np
from .functional_recovery import RecoveryCost

ACTIONS=('accept','first','second','full','abstain')
FEATURES=('confidence','release','activity','novelty','recent','first_density','second_density')

def _features(x):
    a=np.asarray(x,dtype=float)
    if a.ndim!=2 or a.shape[1]!=len(FEATURES) or not len(a) or not np.isfinite(a).all() or np.any((a<0)|(a>1)):
        raise ValueError('invalid pre-outcome features')
    return a

def _binary(x,shape):
    a=np.asarray(x)
    if a.shape!=shape or not np.all((a==0)|(a==1)):raise ValueError('invalid binary data')
    return a.astype(bool)

@dataclass(frozen=True)
class SelectivePolicy:
    mean:np.ndarray
    scale:np.ndarray
    weights:np.ndarray
    cost:RecoveryCost
    min_release:float
    def scores(self,features,ticks,awake,remaining):
        x=_features(features);n=len(x);t=np.asarray(ticks);r=np.asarray(remaining)
        a=_binary(awake,(n,))
        if t.shape!=(n,4) or t.dtype.kind not in 'iu' or np.any(t<0) or np.any(t[:,0]!=0) or np.any(t[:,1:3]!=12) or np.any(t[:,3]<12):raise ValueError('invalid action durations')
        if r.shape!=(n,) or r.dtype.kind not in 'iu' or np.any(r<0):raise ValueError('invalid remaining budget')
        z=np.c_[np.clip((x-self.mean)/self.scale,-4,4),np.ones(n)]
        v=np.clip(z@self.weights,-self.cost.error,0)-self.cost.tick*t
        allow=a[:,None]&(t<=self.cost.max_ticks)&(t<=r[:,None]);allow[:,1:]&=x[:,1,None]>=self.min_release
        return np.c_[np.where(allow,v,-np.inf),np.full(n,-self.cost.abstain)]
    def choose(self,features,ticks,awake,remaining,*,allow_full=True):
        v=self.scores(features,ticks,awake,remaining)
        if not allow_full:v[:,3]=-np.inf
        return np.array(ACTIONS)[v.argmax(1)]

def fit_policy(features,correct,awake,*,cost=RecoveryCost(),min_release=.20,ridge=8.):
    x=_features(features);n=len(x);c=_binary(correct,(n,4));a=_binary(awake,(n,4))
    if not isinstance(cost,RecoveryCost) or not np.isfinite(min_release) or not 0<=min_release<=1 or not np.isfinite(ridge) or ridge<=0:raise ValueError('invalid policy parameters')
    y=np.where(a,-cost.error*(1-c.astype(float)),-cost.abstain)
    m=x.mean(0);s=np.maximum(x.std(0),.02);z=np.c_[np.clip((x-m)/s,-4,4),np.ones(n)]
    p=np.eye(z.shape[1])*ridge;p[-1,-1]=.1;w=np.linalg.solve(z.T@z+p,z.T@y)
    for v in (m,s,w):v.setflags(write=False)
    return SelectivePolicy(m,s,w,cost,float(min_release))

@dataclass
class RecoveryBudget:
    """Hard cumulative tick cap for an evaluation session, not an ATP model."""
    capacity:int=72
    spent:int=0
    def __post_init__(self):
        if type(self.capacity) is not int or type(self.spent) is not int or not 0<=self.spent<=self.capacity:raise ValueError('invalid budget')
    @property
    def remaining(self):return self.capacity-self.spent
    def charge(self,ticks):
        if type(ticks) is not int or not 0<=ticks<=self.remaining:raise ValueError('recovery budget exceeded')
        self.spent+=ticks
