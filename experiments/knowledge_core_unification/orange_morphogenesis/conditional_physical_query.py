"""M137 history-conditional physical likelihoods for active observation.

FIT-only empirical joint bin counts conditional on previously observed
scalars; Dirichlet backoff to frozen marginal. Selection uses conditional
expected entropy, not repeated unconditional likelihood. No held label.
"""
from dataclasses import dataclass
import numpy as np
from .active_physical_query import fit_measurements,entropy,_prob

@dataclass(frozen=True)
class ConditionalMeasurements:
    marginal:object
    labels:np.ndarray
    bins:np.ndarray
    strength:float
    def likelihood(self,history):
        if not history:return self.marginal.likelihood
        mask=np.ones(len(self.labels),dtype=bool);used=set()
        for q,b in history:
            if type(q)is not int or type(b)is not int or not 0<=q<len(self.marginal.indices) or not 0<=b<self.marginal.likelihood.shape[2] or q in used:raise ValueError('unique observed scalar history')
            used.add(q);mask&=self.bins[:,q]==b
        a=self.marginal.likelihood*self.strength
        if np.any(mask):
            np.add.at(a,(np.arange(len(self.marginal.indices))[:,None],self.labels[mask][None,:],self.bins[mask].T),1.)
        return a/a.sum(2,keepdims=True)
    def select(self,p,history=()):
        p=_prob(p);base=entropy(p);lik=self.likelihood(history);used={q for q,b in history}
        scores=[]
        for q,a in enumerate(lik):
            if q in used:continue
            y=p@a;after=sum(float(m)*entropy(_prob(p*a[:,j])) for j,m in enumerate(y) if m>0)
            scores.append((base-after,-q))
        if not scores:return None
        gain,neg=max(scores);return -neg,float(gain)
    def update(self,p,history,query,value):
        if query in {q for q,b in history} or not np.isfinite(value):raise ValueError('new finite observation only')
        b=int(np.searchsorted(self.marginal.edges[query],value,side='right'))
        a=self.likelihood(history)[query,:,b]
        return _prob(_prob(p)*a),tuple(history)+((query,b),)

def fit_conditional(x,y,k,indices,*,bins=5,alpha=1.,strength=6.):
    if not np.isfinite(strength) or strength<=0:raise ValueError('positive marginal backoff')
    m=fit_measurements(x,y,k,indices,bins=bins,alpha=alpha)
    a=np.asarray(x,float);b=np.stack([np.searchsorted(edge,a[:,i],side='right') for i,edge in zip(m.indices,m.edges)],axis=1)
    y=np.asarray(y,int).copy();y.setflags(write=False);b.setflags(write=False)
    return ConditionalMeasurements(m,y,b,float(strength))
