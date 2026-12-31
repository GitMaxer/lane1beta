"""M134 information-gain selection of actual scalar physical observations.
FIT-only conditional histograms over frozen discovered physical domains.
Query receives only a prior, selects a feature, and observes its value
later. No hidden target or held outcome is used in query choice.
"""
from dataclasses import dataclass
import numpy as np

def entropy(p):
    p=np.asarray(p,float);nz=p>0
    return float(-np.sum(p[nz]*np.log(p[nz])))

def _prob(p):
    a=np.asarray(p,float)
    if a.ndim!=1 or not np.isfinite(a).all() or np.any(a<0) or not a.sum()>0:raise ValueError('finite nonzero probability')
    return a/a.sum()

@dataclass(frozen=True)
class MeasurementModel:
    indices:tuple
    edges:tuple
    likelihood:np.ndarray # feature, domain, bin
    def select(self,prior,excluded=()):
        p=_prob(prior);base=entropy(p);scores=[]
        if len(p)!=self.likelihood.shape[1]:raise ValueError('physical domain shape')
        for q,a in enumerate(self.likelihood):
            if q in excluded:continue
            y=p@a;after=0.
            for j,m in enumerate(y):
                if m>0:after+=m*entropy(_prob(p*a[:,j]))
            scores.append((base-after,-q))
        if not scores:return None
        gain,neg=max(scores);return -neg,float(gain)
    def update(self,prior,query,value):
        if type(query)is not int or not 0<=query<len(self.indices) or not np.isfinite(value):raise ValueError('qualified observed scalar')
        p=_prob(prior);b=int(np.searchsorted(self.edges[query],value,side='right'))
        return _prob(p*self.likelihood[query,:,b])

def fit_measurements(x,y,k,indices,*,bins=5,alpha=1.):
    x=np.asarray(x,float);y=np.asarray(y,int);indices=tuple(indices)
    if x.ndim!=2 or len(x)!=len(y) or not np.isfinite(x).all() or k<2 or np.any(y<0) or np.any(y>=k) or len(set(indices))!=len(indices) or any(i<0 or i>=x.shape[1] for i in indices) or bins<2 or alpha<=0:raise ValueError('finite independent FIT observations')
    edges=[];lik=[]
    for i in indices:
        edge=np.quantile(x[:,i],np.arange(1,bins)/bins)
        count=np.full((k,bins),float(alpha));j=np.searchsorted(edge,x[:,i],side='right');np.add.at(count,(y,j),1.)
        edges.append(tuple(map(float,edge)));lik.append(count/count.sum(1,keepdims=True))
    a=np.stack(lik);a.setflags(write=False)
    return MeasurementModel(indices,tuple(edges),a)
