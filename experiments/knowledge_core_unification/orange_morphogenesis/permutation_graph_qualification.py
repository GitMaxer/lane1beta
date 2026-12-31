"""M399: source-group permutation max statistic for anonymous graph search.
Conditional on invariance of complete participant profiles to independent
action-identity permutations, compare maximum across all 60 graphs with
maxima for independent randomly permuted profiles; include original, never
zero p-value. Test FIT and CAL independently, require same topology and
both p<=alpha. This tests a global exchangeability null, NOT a calibrated
probability of the winning graph being correct or universal source truth.
"""
from dataclasses import dataclass
from threading import RLock
import numpy as np
from .anonymous_transition_discovery import AnonymousGraphDiscovery,GraphHypothesis,profiles,_P,score_all
from .active_observer_context import _pin
from .knowledge_numeric_primitives import digest_array

def max_statistic(X):
    """Vectorized projection energy for batches of complete profiles.
    P^2=P and P^T=P, so trace(P Σ) = ||PX||².
    """
    t=np.asarray(X,dtype=np.float64)
    if t.ndim!=4 or t.shape[2:]!=(6,6)or not t.shape[0]or not t.shape[1]or not np.isfinite(t).all():raise ValueError('finite profile batch')
    total=np.sum(t*t,axis=(1,2));valid=total>1e-14
    S=np.einsum('rnac,rnbc->rcab',t,t)
    energy=np.einsum('kab,rcab->rkc',_P,S,optimize=True)
    frac=np.divide(energy,total[:,None,:],out=np.zeros_like(energy),where=valid[:,None,:])
    s=np.maximum(frac-1/3,0.)*valid[:,None,:]
    return np.max(np.sum(s,axis=-1)/np.maximum(valid.sum(1)[:,None],1),axis=1)
def permutation_test(X,*,seed,repetitions=255):
    X=np.asarray(X,dtype=np.float64)
    if type(seed)is not int or type(repetitions)is not int or not 19<=repetitions<=4095:raise ValueError('fixed bounded randomization plan')
    observed=max_statistic(X[None])[0];raw=float(np.max(score_all(X)))
    if not np.isclose(observed,raw,rtol=0.,atol=1e-12):raise AssertionError('exact projection statistic mismatch')
    rng=np.random.default_rng(seed);blocks=[]
    for first in range(0,repetitions,64):
        n=min(64,repetitions-first)
        # Uniform independent within-participant permutations; the same
        # complete six-channel measurement moves together.
        ix=np.stack([rng.permutation(6)for _ in range(n*len(X))]).reshape(n,len(X),6);xp=X[np.arange(len(X))[None,:,None],ix,:]
        blocks.append(max_statistic(xp))
    null=np.concatenate(blocks)
    # Count numerical ties conservatively, including exact relabeling ties.
    exceed=int(np.count_nonzero(null>=observed-1e-12));return float(observed),(1+exceed)/(repetitions+1),exceed,digest_array(null)

@dataclass(frozen=True)
class PermutationGraphReceipt:
    qualification:str
    graph:GraphHypothesis
    fit_p:float
    cal_p:float
    execution_permitted:bool=False

class PermutationGraphQualification:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable permutation gate')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable permutation gate')
        object.__delattr__(self,key)
    def __init__(self,fit,cal,*,seed,alpha=.05,repetitions=255):
        if type(alpha)is not float or not 0<alpha<1:raise ValueError('fixed null significance')
        f,c=tuple(fit),tuple(cal);self._base=AnonymousGraphDiscovery(f,c,mode='raw')
        X,*_=profiles(f);Y,*_=profiles(c)
        self.fit_test=permutation_test(X,seed=seed,repetitions=repetitions);self.cal_test=permutation_test(Y,seed=seed+1,repetitions=repetitions)
        self._lock=RLock();self._alpha=alpha;self._pin=_pin(('anonymous-graph-maxT-v1',self._base.pin(),seed,repetitions,alpha,self.fit_test,self.cal_test));self._sealed=True
    def pin(self):return self._pin
    def read(self,*,expected_qualification):
        with self._lock,self._base._lock:
            if expected_qualification!=self._pin:raise ValueError('current qualification required')
            r=self._base.read(expected_lease=self._base.pin())
            if r is None or max(self.fit_test[1],self.cal_test[1])>self._alpha:return None
            return PermutationGraphReceipt(self._pin,r,self.fit_test[1],self.cal_test[1])
    def verify(self,receipt,*,expected_qualification):
        if type(receipt)is not PermutationGraphReceipt or receipt.execution_permitted is not False or type(receipt.fit_p)is not float or type(receipt.cal_p)is not float:return False
        with self._lock:
            try:current=self.read(expected_qualification=expected_qualification)
            except ValueError:return False
            return current==receipt
    def withdraw(self,source,*,expected_qualification,expected_source):
        with self._lock,self._base._lock:
            if expected_qualification!=self._pin:raise ValueError('current qualification required')
            self._base.withdraw(source,expected_lease=self._base.pin(),expected_source=expected_source)
