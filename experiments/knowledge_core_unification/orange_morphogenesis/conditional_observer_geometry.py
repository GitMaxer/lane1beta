"""M393: regularized continuous observation geometry across action regions.

Each fit participant supplies six observed transitions; one coordinate is
one measured delta, not a categorical identity or an observed fact.
A query reveals only the six measured deltas of the requested action.
Gaussian conditional geometry is a detached predictive approximation.
No execution, no native output, no source authentication. FIT is fixed;
CAL selection is implemented in the separate benchmark.
"""
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
from types import MappingProxyType
import numpy as np
from scipy.special import ndtr
from .active_observer_context import ACTIONS,_hex,_pin
from .knowledge_numeric_primitives import frozen,digest_array

@dataclass(frozen=True)
class MeasuredDelta:
    source:str
    group:str
    action:int
    content:str
    values:tuple
    def validate(self):
        if any(type(x)is not str or not x for x in (self.source,self.group))or type(self.action)is not int or self.action not in ACTIONS or not _hex(self.content)or type(self.values)is not tuple or len(self.values)!=6 or any(type(v)is not float or not np.isfinite(v)for v in self.values):raise ValueError('explicit finite observed six-channel delta')
    def pin(self):
        self.validate();return _pin((self.source,self.group,self.action,self.content,self.values))
@dataclass(frozen=True)
class GeometrySession:
    model:str
    group:str
    query:tuple
    target:tuple
    history:tuple=()
    def pin(self):return _pin((self.model,self.group,self.query,self.target,tuple(x.pin()for x in self.history)))

def indices(actions):return np.array([6*(a-7)+i for a in actions for i in range(6)],dtype=int)

class ConditionalObserverGeometry:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable calibrated geometry')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable calibrated geometry')
        object.__delattr__(self,key)
    def __init__(self,fit,*,shrinkage,structural_prior=None):
        if type(shrinkage)is not float or not 0<=shrinkage<=1:raise ValueError('bounded shrinkage')
        g={};sources={};contents=set()
        for p in fit:
            if type(p)is not MeasuredDelta:raise ValueError('explicit FIT measurement')
            p.validate()
            if p.source in sources or p.content in contents or p.action in g.setdefault(p.group,{}):raise ValueError('distinct FIT source, content, observation')
            g[p.group][p.action]=p;sources[p.source]=p.pin();contents.add(p.content)
        if len(g)<3 or any(set(x)!=set(ACTIONS)for x in g.values()):raise ValueError('complete independent FIT profiles')
        X=np.asarray([[v for a in ACTIONS for v in group[a].values]for _,group in sorted(g.items())]);self._mu=frozen(X.mean(0));self._scale=frozen(np.maximum(X.std(0,ddof=1),.01));z=(X-self._mu)/self._scale
        K=z.T@z/(len(X)-1);diag=np.maximum(np.diag(K),.25)
        if structural_prior is None:
            # historical M393 arithmetic/pin retained exactly.
            C=(1-shrinkage)*K+shrinkage*np.diag(diag)+.05*np.diag(diag)+(1-shrinkage)*np.diag(diag-np.diag(K));prior_pin=None
        else:
            R=np.asarray(structural_prior)
            if R.dtype!=np.float64 or R.shape!=(36,36) or not np.isfinite(R).all() or not np.array_equal(R,R.T) or not np.array_equal(np.diag(R),np.ones(36)) or np.linalg.eigvalsh(R)[0]<-1e-12:raise ValueError('explicit PSD correlation prior with unit diagonal')
            R=frozen(R);prior_pin=digest_array(R);scale=np.sqrt(diag);structured=scale[:,None]*R*scale[None,:]
            np.fill_diagonal(structured,diag)
            C=(1-shrinkage)*K+shrinkage*structured+.05*np.diag(diag)+(1-shrinkage)*np.diag(diag-np.diag(K))
            if np.linalg.eigvalsh(C)[0]<=0:raise ValueError('strictly positive conditional geometry')
        # Equal diagonals at every shrinkage. Exact prior independent of context.
        self._cov=frozen(C);self._sources=MappingProxyType(sources);self._contents=frozenset(contents);self._groups=frozenset(g);self._lock=RLock();self._retired=False;self.shrinkage=shrinkage
        payload=('continuous-observer-geometry-v1',shrinkage,tuple(sorted(sources.items())),digest_array(self._mu),digest_array(self._scale),digest_array(C))
        self._pin=_pin(payload if prior_pin is None else ('continuous-observer-structural-v1',prior_pin,payload));self._sealed=True
    def pin(self):return self._pin
    def _check(self,p):
        if self._retired or p!=self._pin:raise ValueError('current geometry required')
    def withdraw_fit(self,source,*,expected_model,expected_source):
        with self._lock:
            self._check(expected_model)
            if source not in self._sources or self._sources[source]!=expected_source:raise ValueError('current FIT source')
            object.__setattr__(self,'_retired',True)
    def start(self,group,query,target,*,expected_model):
        with self._lock:
            self._check(expected_model);query,target=tuple(query),tuple(target)
            if type(group)is not str or not group or group in self._groups or not query or not target or len(set(query+target))!=len(query+target)or any(type(a)is not int or a not in ACTIONS for a in query+target):raise ValueError('independent held and disjoint action sets')
            return GeometrySession(expected_model,group,query,target)
    def _session(self,s,p):
        if type(s)is not GeometrySession or type(s.history)is not tuple or type(s.query)is not tuple or type(s.target)is not tuple:raise ValueError('canonical geometry session')
        self._check(s.model);self.start(s.group,s.query,s.target,expected_model=s.model)
        used=set();sources=set(self._sources);contents=set(self._contents)
        for o in s.history:
            if type(o)is not MeasuredDelta:raise ValueError('explicit measured query')
            o.validate()
            if o.action not in s.query or o.action in used or o.group!=s.group or o.source in sources or o.content in contents:raise ValueError('fresh requested observation')
            used.add(o.action);sources.add(o.source);contents.add(o.content)
        if p!=s.pin():raise ValueError('stale geometry session')
        return used
    def observe(self,s,observation,*,expected_session,requested_action):
        with self._lock:
            self._session(s,expected_session)
            if type(observation)is not MeasuredDelta or observation.action!=requested_action:raise ValueError('requested action mismatch')
            q=GeometrySession(s.model,s.group,s.query,s.target,s.history+(observation,));self._session(q,q.pin());return q
    def _condition(self,s):
        C=self._cov
        if not s.history:return np.zeros(36),C
        q=indices([x.action for x in s.history]);y=(np.array([v for x in s.history for v in x.values])-self._mu[q])/self._scale[q]
        k=C[:,q];B=np.linalg.solve(C[np.ix_(q,q)],k.T).T
        return B@y,C-B@k.T
    def predict(self,s,*,expected_session):
        with self._lock:
            self._session(s,expected_session);m,C=self._condition(s);t=indices(s.target)
            mu=self._mu[t]+self._scale[t]*m[t];sigma=self._scale[t]*np.sqrt(np.maximum(np.diag(C)[t],1e-12))
            neg=ndtr((-.05-mu)/sigma);low=ndtr((.05-mu)/sigma);p=np.stack((neg,low-neg,1-low),axis=-1).reshape(len(s.target),6,3)
            return p
    def scores(self,s,*,expected_session):
        with self._lock:
            used=self._session(s,expected_session);_,C=self._condition(s);t=indices(s.target);v=np.maximum(np.diag(C)[t],1e-12);out={}
            for a in s.query:
                if a in used:continue
                q=indices((a,));k=C[np.ix_(t,q)];B=np.linalg.solve(C[np.ix_(q,q)],k.T).T;new=np.maximum(v-np.sum(B*k,axis=1),1e-12)
                out[a]=float(np.mean(.5*np.log(v/new)))
            return out
    def choose(self,s,*,expected_session):
        with self._lock:
            v=self.scores(s,expected_session=expected_session)
            return max(v,key=lambda a:(v[a],-a))if v else None
