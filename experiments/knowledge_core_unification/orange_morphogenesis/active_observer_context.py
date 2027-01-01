"""M392 prediction-oriented acquisition of another observation from a held group.

Exact finite prototype mixture, measured ternary channels (zero is explicit
deadband, not missing). Target actions are disjoint from all queried actions.
Information gain concerns predictions, not merely identity of a prototype.
Source grouping/content is supplied, not authenticated. No factual owner,
environment execution, or native semantics. Explicit model invalidation.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from threading import RLock
from types import MappingProxyType
import numpy as np
from .knowledge_numeric_primitives import frozen,digest_array

ACTIONS=tuple(range(7,13))
OUTCOMES=np.asarray(list(product(range(3),repeat=6)),dtype=np.int8)
OUTCOMES.setflags(write=False)
def _pin(x):return sha256(repr(x).encode()).hexdigest()
def _hex(p):return type(p)is str and len(p)==64 and all(c in '0123456789abcdef'for c in p)
def entropy(p):return -np.sum(p*np.log(np.maximum(p,1e-300)),axis=-1)

@dataclass(frozen=True)
class MeasuredSigns:
    source:str
    group:str
    action:int
    content:str
    signs:tuple
    def validate(self):
        if any(type(x)is not str or not x for x in (self.source,self.group))or type(self.action)is not int or self.action not in ACTIONS or not _hex(self.content)or type(self.signs)is not tuple or len(self.signs)!=6 or any(type(v)is not int or v not in (-1,0,1)for v in self.signs):raise ValueError('six explicitly observed ternary channels')
    def pin(self):
        self.validate();return _pin((self.source,self.group,self.action,self.content,self.signs))

@dataclass(frozen=True)
class ObserverSession:
    model:str
    group:str
    query:tuple
    targets:tuple
    history:tuple=()
    def pin(self):return _pin((self.model,self.group,self.query,self.targets,tuple(p.pin()for p in self.history)))

class ActiveObserverContext:
    def __setattr__(self,name,value):
        if getattr(self,"_sealed",False):raise AttributeError("immutable FIT context model")
        object.__setattr__(self,name,value)
    def __delattr__(self,key):
        if getattr(self,"_sealed",False):raise AttributeError("immutable FIT context model")
        object.__delattr__(self,key)
    def __init__(self,fit,*,noise=.25):
        if type(noise)is not float or not .0<noise<1.:raise ValueError('finite fixed mixture noise')
        self._lock=RLock();self._retired=False;groups={};source={};contents=set()
        for p in fit:
            if type(p)is not MeasuredSigns:raise ValueError('explicit FIT observation')
            p.validate()
            if p.source in source or p.content in contents or p.action in groups.setdefault(p.group,{}):raise ValueError('unique FIT source, content, and group-action')
            source[p.source]=p.pin();contents.add(p.content);groups[p.group][p.action]=p
        if len(groups)<2 or any(set(g)!=set(ACTIONS)for g in groups.values()):raise ValueError('complete independent FIT profiles')
        self._groups=frozenset(groups);self._sources=MappingProxyType(source);self._content=frozenset(contents)
        raw=np.asarray([[groups[g][a].signs for a in ACTIONS]for g in sorted(groups)],dtype=np.int8)+1
        self._profiles=frozen(raw);self.noise=noise
        # Each component models independent ternary measurement errors
        # conditional on a complete FIT profile, not independent observers.
        prob=np.eye(3)[raw]*(1-noise)+noise/3
        self._probs=frozen(prob);self._likelihoods=frozen(np.stack([np.prod(prob[:,i,np.arange(6)[None,:],OUTCOMES],axis=-1).T for i in range(6)]))
        # shape: action, 729 candidate outcomes, J FIT components
        if self._likelihoods.shape!=(6,len(OUTCOMES),len(groups)):raise AssertionError(self._likelihoods.shape)
        if not np.allclose(self._likelihoods.sum(1),1.):raise AssertionError('normalized channel likelihood')
        self._pin=_pin(('active-observer-v1',noise,tuple(sorted(source.items())),digest_array(raw)));self._sealed=True
    def pin(self):return self._pin
    def _check(self,pin):
        if self._retired or pin!=self._pin:raise ValueError('current model required')
    def withdraw_fit(self,source,*,expected_model,expected_source):
        with self._lock:
            self._check(expected_model)
            if source not in self._sources or self._sources[source]!=expected_source:raise ValueError('current FIT source')
            object.__setattr__(self,"_retired",True)
    def start(self,group,query,targets,*,expected_model):
        with self._lock:
            self._check(expected_model);query,targets=tuple(query),tuple(targets)
            if type(group)is not str or not group or group in self._groups or not query or not targets or len(set(query+targets))!=len(query+targets)or any(type(a)is not int or a not in ACTIONS for a in query+targets):raise ValueError('independent held group and disjoint action sets')
            return ObserverSession(expected_model,group,query,targets)
    def _session(self,s,expected_session):
        if type(s)is not ObserverSession or type(s.history)is not tuple or type(s.query)is not tuple or type(s.targets)is not tuple:raise ValueError('current observer session')
        self._check(s.model)
        base=self.start(s.group,s.query,s.targets,expected_model=s.model)
        sources=set(self._sources);contents=set(self._content);used=set()
        for p in s.history:
            if type(p)is not MeasuredSigns:raise ValueError('measured query outcome')
            p.validate()
            if p.group!=s.group or p.action not in base.query or p.action in used or p.source in sources or p.content in contents:raise ValueError('fresh independent requested observation')
            used.add(p.action);sources.add(p.source);contents.add(p.content)
        if expected_session!=s.pin():raise ValueError('stale observer session')
        return used
    def posterior(self,s,*,expected_session):
        with self._lock:
            self._session(s,expected_session);w=np.full(len(self._profiles),1./len(self._profiles))
            for p in s.history:
                y=np.asarray(p.signs)+1;w*=np.prod(self._probs[:,p.action-7,np.arange(6),y],axis=1);w/=w.sum()
            return w
    def predict(self,s,*,expected_session):
        with self._lock:
            w=self.posterior(s,expected_session=expected_session);return np.einsum('j,jact->act',w,self._probs[:,np.asarray(s.targets)-7])
    def scores(self,s,*,expected_session):
        with self._lock:
            w=self.posterior(s,expected_session=expected_session);targets=self._probs[:,np.asarray(s.targets)-7].reshape(len(w),-1,3)
            h=float(np.mean(entropy(np.einsum('j,jct->ct',w,targets))));ans={}
            for a in s.query:
                if any(p.action==a for p in s.history):continue
                joint=self._likelihoods[a-7]*w;mass=joint.sum(1);post=joint/mass[:,None];pred=np.einsum('yj,jct->yct',post,targets)
                gain=h-float(mass@entropy(pred).mean(1));ans[a]=(max(0.,gain),float(entropy(mass)))
            return ans
    def choose(self,s,*,expected_session,mode='active'):
        with self._lock:
            v=self.scores(s,expected_session=expected_session)
            if mode not in ('active','query-entropy'):raise ValueError('fixed acquisition rule')
            if not v:return None
            return max(v,key=lambda a:(v[a][0 if mode=='active'else 1],-a))
    def observe(self,s,observation,*,expected_session,requested_action):
        with self._lock:
            self._session(s,expected_session)
            if type(observation)is not MeasuredSigns or observation.action!=requested_action:raise ValueError('observation must match requested action')
            q=ObserverSession(s.model,s.group,s.query,s.targets,s.history+(observation,));self._session(q,q.pin());return q
