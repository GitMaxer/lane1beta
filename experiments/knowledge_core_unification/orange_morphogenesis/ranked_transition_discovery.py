"""M400: compare rank-2 closed-cycle vs rank-3 inverse-only geometry.
Six opaque actions, 60 rank-2 oriented graph spaces and 15 rank-3 inverse
matchings. Rank 3 only identifies reverse pairs, NOT a unique four-state
tree. Gaussian projected covariance model with fixed FIT variances;
CAL must prefer FIT winner, improve over isotropic FIT reference and
pass independent CAL max-permutation null (all 75 fixed FIT candidates).
No fitting on CAL or HELD. Global exchangeability null only, not a
posterior probability of correct topology. Source identities supplied.
"""
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
import numpy as np
from .anonymous_transition_discovery import HYPOTHESES,_P,profiles,_winner
from .active_observer_context import ACTIONS,_pin
from .knowledge_numeric_primitives import frozen,digest_array

def matchings(xs):
    if not xs:yield ();return
    a=xs[0]
    for b in xs[1:]:
        for rest in matchings(tuple(x for x in xs[1:]if x!=b)):yield ((a,b),)+rest
PAIRS=tuple(matchings(tuple(range(6))))
if len(PAIRS)!=15:raise AssertionError
def _pair_projector(pairs):
    p=np.zeros((6,6),dtype=np.float64)
    for a,b in pairs:p[a,a]=p[b,b]=.5;p[a,b]=p[b,a]=-.5
    return p
PROJECTORS=frozen(np.concatenate([_P,np.stack([_pair_projector(x)for x in PAIRS])]))
RANKS=frozen(np.asarray([2]*len(HYPOTHESES)+[3]*len(PAIRS),dtype=np.float64))
def energies(X):
    t=np.asarray(X,dtype=np.float64)
    if t.ndim!=4 or t.shape[2:]!=(6,6)or not t.shape[0]or not t.shape[1]or not np.isfinite(t).all():raise ValueError('finite profile batch')
    S=np.einsum('rnac,rnbc->rcab',t,t)/t.shape[1];total=np.trace(S,axis1=-2,axis2=-1);inside=np.einsum('kab,rcab->rkc',PROJECTORS,S,optimize=True)
    inside=np.clip(inside,0.,total[:,None,:]);outside=np.maximum(total[:,None,:]-inside,0.)
    return inside,outside,total
def fit_variance(X):
    i,o,t=energies(np.asarray(X)[None]);i,o,t=i[0],o[0],t[0];r=RANKS[:,None];base=np.maximum(t/6,1e-10)
    li=np.maximum(i/r,.03*base);lo=np.maximum(o/(6-r),.03*base);bad=(li<lo)|(t[None,:]<=6e-10)
    li=np.where(bad,base,li);lo=np.where(bad,base,lo)
    return frozen(li),frozen(lo),frozen(base)
def likelihood_scores(X,params):
    i,o,t=energies(X);li,lo,base=params;r=RANKS[:,None]
    return np.mean(-.5*(r*np.log(li/base)+(6-r)*np.log(lo/base)+i/li+o/lo-t[:,None,:]/base),axis=-1)
def energy_scores(X):
    i,o,t=energies(np.asarray(X)[None]);frac=np.divide(i[0],t[0],out=np.zeros_like(i[0]),where=t[0]>1e-14)
    return np.mean(np.maximum((frac-RANKS[:,None]/6)/(1-RANKS[:,None]/6),0.),axis=1)
def cal_max_test(X,params,*,seed,repetitions=255):
    if type(seed)is not int or type(repetitions)is not int or not 19<=repetitions<=4095:raise ValueError('fixed bounded randomization')
    X=np.asarray(X,dtype=np.float64);observed=float(likelihood_scores(X[None],params).max());rng=np.random.default_rng(seed);blocks=[]
    for first in range(0,repetitions,64):
        n=min(64,repetitions-first);ix=np.stack([rng.permutation(6)for _ in range(n*len(X))]).reshape(n,len(X),6);xp=X[np.arange(len(X))[None,:,None],ix,:]
        blocks.append(likelihood_scores(xp,params).max(1))
    null=np.concatenate(blocks);exceed=int(np.count_nonzero(null>=observed-1e-12))
    return observed,(1+exceed)/(repetitions+1),digest_array(null)
def inverse_pairs(index):
    P=PROJECTORS[index]
    # rank2 reverse edges have P=-1/3; rank3 inverse pair P=-1/2.
    return tuple((ACTIONS[a],ACTIONS[b])for a in range(6)for b in range(a+1,6)if P[a,b]<-.3)
@dataclass(frozen=True)
class RankedGraphHypothesis:
    lease:str
    rank:int
    projector:tuple
    inverse_pairs:tuple
    anonymous_edges:tuple
    fit_gap:float
    cal_gap:float
    cal_p:float
    inferred:bool=True
    execution_permitted:bool=False
class RankedTransitionDiscovery:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable ranked geometry')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable ranked geometry')
        object.__delattr__(self,key)
    def __init__(self,fit,cal,*,seed,alpha=.05,repetitions=255,min_gap=1e-6):
        if type(alpha)is not float or not 0<alpha<1 or type(min_gap)is not float or not np.isfinite(min_gap)or min_gap<=0:raise ValueError('fixed null and agreement policy')
        X,fg,fs,fc=profiles(fit);Y,cg,cs,cc=profiles(cal)
        if fg&cg or set(fs)&set(cs)or fc&cc:raise ValueError('independent source/group/content')
        params=fit_variance(X);sf=likelihood_scores(X[None],params)[0];sc=likelihood_scores(Y[None],params)[0];i,margin=_winner(sf);j,_=_winner(sc)
        cal_gap=float(sc[i]-max(sc[k]for k in range(len(sc))if k!=i));test=cal_max_test(Y,params,seed=seed,repetitions=repetitions)
        self._params=params;self._index=i;self._fit_gap=margin;self._cal_gap=cal_gap;self._test=test;self._qualified=bool(i==j and margin>=min_gap and cal_gap>=min_gap and sf[i]>0 and sc[i]>0 and test[1]<=alpha);self._lock=RLock();self._retired=False;self._sources=MappingProxyType({**fs,**cs});self._fit_sources=MappingProxyType(fs);self._cal_sources=MappingProxyType(cs)
        self._pin=_pin(('ranked-transition-v1',seed,repetitions,alpha,min_gap,tuple(sorted(fs.items())),tuple(sorted(cs.items())),tuple(digest_array(x)for x in params),digest_array(sf),digest_array(sc),test,i,self._qualified));self._sealed=True
    def pin(self):return self._pin
    def read(self,*,expected_lease):
        with self._lock:
            if expected_lease!=self._pin or self._retired:raise ValueError('current rank lease')
            if not self._qualified:return None
            i=self._index;rank=int(RANKS[i]);edges=HYPOTHESES[i][1]if rank==2 else ()
            return RankedGraphHypothesis(self._pin,rank,tuple(map(float,PROJECTORS[i].ravel())),inverse_pairs(i),edges,self._fit_gap,self._cal_gap,self._test[1])
    def verify(self,receipt,*,expected_lease):
        if type(receipt)is not RankedGraphHypothesis or receipt.inferred is not True or receipt.execution_permitted is not False or type(receipt.rank)is not int or type(receipt.cal_p)is not float:return False
        with self._lock:
            try:current=self.read(expected_lease=expected_lease)
            except ValueError:return False
            return receipt==current
    def withdraw(self,source,*,expected_lease,expected_source):
        with self._lock:
            if expected_lease!=self._pin or self._retired or source not in self._sources or self._sources[source]!=expected_source:raise ValueError('current source lease')
            object.__setattr__(self,'_retired',True)
