"""Bounded recovery-action policy, using completed paired outcomes only.
This experimental policy chooses actions, never a new class prediction. The
caller executes at most one recovery action and uses the same frozen readout.
"""
from dataclasses import dataclass
import numpy as np

ACTIONS=('accept','repeat','wait_repeat','abstain')

@dataclass(frozen=True)
class RecoveryCost:
    error: float=1.0
    abstain: float=.35
    tick: float=.002
    max_ticks: int=120
    def __post_init__(self):
        if not all(np.isfinite(v) for v in (self.error,self.abstain,self.tick)) or not 0<=self.abstain<=self.error or self.error<=0 or self.tick<0 or type(self.max_ticks) is not int or self.max_ticks<0:
            raise ValueError('invalid resource policy')
    def utility(self,correct,awake,ticks,*,abstain=False):
        if type(ticks) is not int or ticks<0 or ticks>self.max_ticks:raise ValueError('invalid elapsed ticks')
        return -(self.abstain if abstain or not awake else self.error*(not correct))-self.tick*ticks

def _matrix(x):
    a=np.asarray(x,dtype=float)
    if a.ndim!=2 or a.shape[1]!=5 or not len(a) or not np.isfinite(a).all() or np.any((a<0)|(a>1)):raise ValueError('invalid pre-outcome evidence')
    return a

def _budget(ticks,n):
    a=np.asarray(ticks)
    if a.shape!=(n,3) or a.dtype.kind not in 'iu' or np.any(a<0) or np.any(a[:,0]!=0):raise ValueError('invalid planned action ticks')
    return a

@dataclass(frozen=True)
class RecoveryPolicy:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    cost: RecoveryCost
    def scores(self,evidence,ticks,awake):
        x=_matrix(evidence);t=_budget(ticks,len(x));a=np.asarray(awake)
        if a.shape!=(len(x),) or not np.all((a==0)|(a==1)):raise ValueError('invalid phase')
        z=np.c_[np.clip((x-self.mean)/self.scale,-4,4),np.ones(len(x))]
        # Regression predicts gross utility, not calibrated class probabilities.
        values=np.clip(z@self.weights,-self.cost.error,0)-self.cost.tick*t
        values=np.where((t<=self.cost.max_ticks)&a[:,None].astype(bool),values,-np.inf)
        return np.c_[values,np.full(len(x),-self.cost.abstain)]
    def choose(self,evidence,ticks,awake):
        return np.array(ACTIONS)[self.scores(evidence,ticks,awake).argmax(1)]

def fit_policy(evidence,correct,awake,*,cost=RecoveryCost(),ridge=8.):
    """Rows contain completed outcomes for accept, repeat and wait_repeat.
    Actual action costs are applied only at choice; no target is read then.
    """
    x=_matrix(evidence);c=np.asarray(correct);a=np.asarray(awake)
    if c.shape!=(len(x),3) or a.shape!=c.shape or not np.all((c==0)|(c==1)) or not np.all((a==0)|(a==1)) or not np.isfinite(ridge) or ridge<=0 or not isinstance(cost,RecoveryCost):raise ValueError('invalid completed outcomes')
    # The recovery branch is admissible only if all of its ticks are awake.
    y=np.where(a,-cost.error*(1-c.astype(float)),-cost.abstain)
    mean=x.mean(0);scale=np.maximum(x.std(0),.02);z=np.c_[np.clip((x-mean)/scale,-4,4),np.ones(len(x))];p=np.eye(z.shape[1])*ridge;p[-1,-1]=.1
    w=np.linalg.solve(z.T@z+p,z.T@y)
    for v in (mean,scale,w):v.setflags(write=False)
    return RecoveryPolicy(mean,scale,w,cost)
