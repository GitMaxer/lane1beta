"""M403: discover transition geometry with one entire opaque action withheld.
Five observed actions only. The sixth label marks an unmeasured target, not
an endpoint or measured outcome. Restrict 75 prior candidate subspaces to
observed coordinates; compare rank2 vs rank3 using FIT Gaussian parameters
and independent CAL permutation max. If restricted candidate scores tie,
refuse completion rather than infer an unidentifiable structure.
"""
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
import numpy as np
from .active_observer_context import ACTIONS,_pin
from .conditional_observer_geometry import MeasuredDelta
from .ranked_transition_discovery import PROJECTORS,RANKS,inverse_pairs,HYPOTHESES,_winner
from .knowledge_numeric_primitives import frozen,digest_array

def restricted_projectors(missing):
    if type(missing)is not int or missing not in ACTIONS:raise ValueError('opaque target label')
    keep=[i for i,a in enumerate(ACTIONS)if a!=missing];out=[]
    for p,r in zip(PROJECTORS,RANKS):
        v,U=np.linalg.eigh(p[np.ix_(keep,keep)]);rank=int(r);assert np.count_nonzero(v>1e-10)==rank
        A=U[:,-rank:];out.append(A@A.T)
    return frozen(np.asarray(out))
def partial_profiles(rows,missing):
    required=set(ACTIONS)-{missing};groups={};source={};contents=set()
    for p in rows:
        if type(p)is not MeasuredDelta:raise ValueError('explicit observed source')
        p.validate()
        if p.action not in required or p.source in source or p.content in contents or p.action in groups.setdefault(p.group,{}):raise ValueError('no target observation or duplicate source/content')
        groups[p.group][p.action]=p;source[p.source]=p.pin();contents.add(p.content)
    if len(groups)<3 or any(set(g)!=required for g in groups.values()):raise ValueError('five observed actions per group')
    X=np.asarray([[g[a].values for a in sorted(required)]for _,g in sorted(groups.items())],dtype=np.float64)
    return X,frozenset(groups),source,frozenset(contents)
def _energy(X,P):
    X=np.asarray(X,dtype=np.float64)
    if X.ndim!=4 or X.shape[2:]!=(5,6)or not X.shape[0]or not X.shape[1]or not np.isfinite(X).all():raise ValueError('five observed profiles')
    S=np.einsum('rnac,rnbc->rcab',X,X)/X.shape[1];t=np.trace(S,axis1=-2,axis2=-1);i=np.einsum('kab,rcab->rkc',P,S,optimize=True);i=np.clip(i,0.,t[:,None,:]);return i,np.maximum(t[:,None,:]-i,0.),t
def variance(X,P):
    i,o,t=_energy(X[None],P);i,o,t=i[0],o[0],t[0];r=RANKS[:,None];b=np.maximum(t/5,1e-10)
    li=np.maximum(i/r,.03*b);lo=np.maximum(o/(5-r),.03*b);bad=(li<lo)|(t[None,:]<=5e-10)
    return frozen(np.where(bad,b,li)),frozen(np.where(bad,b,lo)),frozen(b)
def likelihood(X,P,params):
    i,o,t=_energy(X,P);li,lo,b=params;r=RANKS[:,None]
    return np.mean(-.5*(r*np.log(li/b)+(5-r)*np.log(lo/b)+i/li+o/lo-t[:,None,:]/b),axis=-1)
def cal_test(X,P,params,seed,repetitions):
    if type(seed)is not int or type(repetitions)is not int or not 19<=repetitions<=4095:raise ValueError('bounded null plan')
    obs=float(likelihood(X[None],P,params).max());rng=np.random.default_rng(seed);blocks=[]
    for first in range(0,repetitions,64):
        n=min(64,repetitions-first);ix=np.stack([rng.permutation(5)for _ in range(n*len(X))]).reshape(n,len(X),5);xp=X[np.arange(len(X))[None,:,None],ix,:];blocks.append(likelihood(xp,P,params).max(1))
    null=np.concatenate(blocks);return obs,(1+int(np.count_nonzero(null>=obs-1e-12)))/(repetitions+1),digest_array(null)
@dataclass(frozen=True)
class PartialGraphReceipt:
    lease:str
    missing:int
    rank:int
    projector:tuple
    inverse_pairs:tuple
    anonymous_edges:tuple
    query:tuple
    inferred:bool=True
    execution_permitted:bool=False

class PartialTransitionDiscovery:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable partial lookup')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable partial lookup')
        object.__delattr__(self,key)
    def __init__(self,fit,cal,missing,*,seed,alpha=.05,repetitions=255):
        if type(alpha)is not float or not 0<alpha<1:raise ValueError('fixed null threshold')
        P=restricted_projectors(missing);X,fg,fs,fc=partial_profiles(fit,missing);Y,cg,cs,cc=partial_profiles(cal,missing)
        if fg&cg or set(fs)&set(cs)or fc&cc:raise ValueError('independent source/group/content')
        params=variance(X,P);sf=likelihood(X[None],P,params)[0];sc=likelihood(Y[None],P,params)[0];i,margin=_winner(sf);j,_=_winner(sc);cal_gap=float(sc[i]-max(sc[k]for k in range(len(sc))if k!=i));test=cal_test(Y,P,params,seed,repetitions)
        self._index=i;self._cal_index=j;self._fit_gap=margin;self._cal_gap=cal_gap;self._test=test;self._params=params;self._P=P;self._missing=missing;self._qualified=bool(i==j and margin>=1e-6 and cal_gap>=1e-6 and sf[i]>0 and sc[i]>0 and test[1]<=alpha);self._sources=MappingProxyType({**fs,**cs});self._retired=False;self._lock=RLock()
        self._pin=_pin(('partial-transition-discovery-v1',missing,seed,repetitions,alpha,tuple(sorted(fs.items())),tuple(sorted(cs.items())),digest_array(P),tuple(digest_array(x)for x in params),digest_array(sf),digest_array(sc),test,self._qualified));self._sealed=True
    def pin(self):return self._pin
    def read(self,*,expected_lease):
        with self._lock:
            if expected_lease!=self._pin or self._retired:raise ValueError('current partial graph required')
            if not self._qualified:return None
            i=self._index;rank=int(RANKS[i]);edges=HYPOTHESES[i][1]if rank==2 else ();query=()
            if edges:
                d={a:(s,t)for a,s,t in edges};s,t=d[self._missing];v=next(x for x in range(3)if x not in (s,t));inverse={p:a for a,p in d.items()};query=(inverse[s,v],inverse[v,t])
            return PartialGraphReceipt(self._pin,self._missing,rank,tuple(map(float,PROJECTORS[i].ravel())),inverse_pairs(i),edges,query)
    def verify(self,receipt,*,expected_lease):
        if type(receipt)is not PartialGraphReceipt or receipt.execution_permitted is not False or receipt.inferred is not True or type(receipt.rank)is not int:return False
        with self._lock:
            try:current=self.read(expected_lease=expected_lease)
            except ValueError:return False
            return receipt==current
    def withdraw(self,source,*,expected_lease,expected_source):
        with self._lock:
            if expected_lease!=self._pin or self._retired or source not in self._sources or self._sources[source]!=expected_source:raise ValueError('current source lease')
            object.__setattr__(self,'_retired',True)
