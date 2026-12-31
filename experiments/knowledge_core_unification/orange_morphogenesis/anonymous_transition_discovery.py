"""M398: infer anonymous 3-state complete directed transition geometry.

Only six opaque action IDs and measured complete six-channel profiles are
provided. No endpoint labels, action language, or correct edge assignment.
Hypothesis class is explicitly limited to three anonymous states with all
six directed transitions; graph identity is incidence Gram equivalence,
so node relabeling and global reversal are not identifiable. Enumerate
all 60 distinct signed Gram hypotheses. FIT ranks by observed gradient
energy above isotropic rank fraction, independent CAL must agree on unique
winner. No claim to general graph or language acquisition; external group
and content identities are supplied, not authenticated.
"""
from dataclasses import dataclass
from itertools import permutations
from threading import RLock
from types import MappingProxyType
import numpy as np
from .conditional_observer_geometry import ACTIONS,MeasuredDelta
from .active_observer_context import _pin
from .knowledge_numeric_primitives import frozen,digest_array

def hypotheses():
    edges=((0,1),(1,0),(1,2),(2,1),(0,2),(2,0));B=np.zeros((6,3),dtype=np.int8)
    for i,(s,t)in enumerate(edges):B[i,s]=-1;B[i,t]=1
    G=B@B.T;pool={}
    for p in permutations(range(6)):
        g=G[np.ix_(p,p)];key=tuple(map(int,g.ravel()))
        pool.setdefault(key,tuple((a,*edges[j])for a,j in zip(ACTIONS,p)))
    if len(pool)!=60:raise AssertionError('distinct anonymous directed topologies')
    return tuple((g,pool[g])for g in sorted(pool))
HYPOTHESES=hypotheses()
_G=frozen(np.asarray([x[0]for x in HYPOTHESES],dtype=np.float64).reshape(-1,6,6))
# For complete three-state directed graph B^T B=6I-2J, so BB^T/6 is
# exactly the rank-2 orthogonal projector without a numerical pseudoinverse.
_P=frozen(_G/6.)

def profiles(rows):
    groups={};source={};contents=set()
    for p in rows:
        if type(p)is not MeasuredDelta:raise ValueError('explicit observed source')
        p.validate()
        if p.source in source or p.content in contents or p.action in groups.setdefault(p.group,{}):raise ValueError('distinct group/action/source/content')
        groups[p.group][p.action]=p;source[p.source]=p.pin();contents.add(p.content)
    if len(groups)<3 or any(set(g)!=set(ACTIONS)for g in groups.values()):raise ValueError('complete independent group profiles')
    X=np.asarray([[g[a].values for a in ACTIONS]for _,g in sorted(groups.items())],dtype=np.float64)
    return X,frozenset(groups),source,frozenset(contents)
def score_all(X,*,mode='raw'):
    X=np.asarray(X,dtype=np.float64)
    if X.ndim!=3 or X.shape[1:]!=(6,6)or not len(X)or not np.isfinite(X).all()or mode not in ('raw','centered','mean'):raise ValueError('finite complete observed profiles and fixed score mode')
    if mode=='centered':X=X-X.mean(0)
    elif mode=='mean':X=X.mean(0,keepdims=True)
    total=np.sum(X*X,axis=(0,1));informative=total>1e-14
    if not informative.any():return np.zeros(len(HYPOTHESES))
    projected=np.einsum('kab,nbc->knac',_P,X);energy=np.sum(projected*projected,axis=(1,2));ratio=energy[:,informative]/total[informative]
    return np.mean(np.maximum(ratio-1/3,0.),axis=1)
def _winner(s):
    order=np.argsort(-s,kind='stable');i=int(order[0]);return i,float(s[i]-s[order[1]])

@dataclass(frozen=True)
class GraphHypothesis:
    lease:str
    gram:tuple
    anonymous_edges:tuple
    fit_gap:float
    cal_gap:float
    inferred:bool=True
    execution_permitted:bool=False

class AnonymousGraphDiscovery:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable discovery lease')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable discovery lease')
        object.__delattr__(self,key)
    def __init__(self,fit,cal,*,mode='raw',min_gap=1e-6):
        if mode not in ('raw','centered','mean') or type(min_gap)is not float or not np.isfinite(min_gap)or min_gap<=0:raise ValueError('fixed score/gap policy')
        X,fg,fs,fc=profiles(fit);Y,cg,cs,cc=profiles(cal)
        if fg&cg or set(fs)&set(cs)or fc&cc:raise ValueError('independent FIT/CAL group, source, content')
        sf=score_all(X,mode=mode);sc=score_all(Y,mode=mode);i,fit_gap=_winner(sf);j,cal_winner_gap=_winner(sc)
        cal_gap=float(sc[i]-max(sc[k]for k in range(len(sc))if k!=i));self._qualified=bool(i==j and fit_gap>=min_gap and cal_gap>=min_gap);self._index=i;self._fit_gap=fit_gap;self._cal_gap=cal_gap;self._mode=mode;self._sources=MappingProxyType({**fs,**cs});self._retired=False;self._lock=RLock()
        self._pin=_pin(('anonymous-transition-graph-v1',mode,min_gap,tuple(sorted(fs.items())),tuple(sorted(cs.items())),digest_array(sf),digest_array(sc),HYPOTHESES[i],self._qualified));self._sealed=True
    def pin(self):return self._pin
    def read(self,*,expected_lease):
        with self._lock:
            if expected_lease!=self._pin or self._retired:raise ValueError('current graph discovery lease required')
            if not self._qualified:return None
            g,e=HYPOTHESES[self._index]
            return GraphHypothesis(self._pin,g,e,self._fit_gap,self._cal_gap)
    def verify(self,receipt,*,expected_lease):
        if type(receipt)is not GraphHypothesis or receipt.inferred is not True or receipt.execution_permitted is not False:return False
        with self._lock:
            try:current=self.read(expected_lease=expected_lease)
            except ValueError:return False
            return receipt==current
    def withdraw(self,source,*,expected_lease,expected_source):
        with self._lock:
            if expected_lease!=self._pin or self._retired or source not in self._sources or self._sources[source]!=expected_source:raise ValueError('current source discovery lease required')
            object.__setattr__(self,'_retired',True)
