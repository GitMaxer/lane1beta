"""M394: independently CAL-qualified continuous context prediction lease.
Single FIT geometry, no factual/source authority duplication. Binding of
FIT/CAL actual measurements, split identities, fixed query/target protocol,
CAL choice and derived policy. Revocation of any CAL dependency invalidates
only derived forecasts. Posterior probabilities are hypotheses, not facts.
Caller supplies verified source/group/content identity; no authentication.
"""
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
import numpy as np
from .conditional_observer_geometry import ACTIONS,MeasuredDelta,GeometrySession,ConditionalObserverGeometry,_pin
from .knowledge_numeric_primitives import frozen,digest_array

@dataclass(frozen=True)
class CalibratedSession:
    lease:str
    base:GeometrySession
    def pin(self):return _pin((self.lease,self.base.pin()))
@dataclass(frozen=True)
class ContextForecast:
    lease:str
    session:str
    probabilities:np.ndarray
    payload_pin:str
    execution_permitted:bool=False
    kind:str='inferred-observer-context'

def _nll(p,rows):
    t=np.array([v.values for v in rows]);y=np.where(abs(t)>=.05,np.sign(t),0).astype(int)+1
    v=np.take_along_axis(p,y[...,None],axis=-1)[...,0]
    return float(np.mean(-np.log(np.maximum(v,1e-12))))

class CalibratedObserverGeometry:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable CAL policy')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable CAL policy')
        object.__delattr__(self,key)
    def __init__(self,fit,cal,query,target,*,structural_prior=None):
        f,c=tuple(fit),tuple(cal);query,target=tuple(query),tuple(target)
        if len(query)<2 or not target or len(set(query+target))!=len(query+target)or any(type(a)is not int or a not in ACTIONS for a in query+target):raise ValueError('fixed disjoint CAL protocol')
        if any(type(p)is not MeasuredDelta for p in f+c):raise ValueError('explicit FIT/CAL observation')
        for p in f+c:p.validate()
        fg={p.group for p in f};fs={p.source for p in f};fc={p.content for p in f};groups={};source={};contents=set()
        for p in c:
            if p.group in fg or p.source in fs or p.content in fc or p.source in source or p.content in contents or p.action in groups.setdefault(p.group,{}):raise ValueError('independent CAL source/group/content')
            groups[p.group][p.action]=p;source[p.source]=p.pin();contents.add(p.content)
        if len(groups)<3 or any(set(g)!=set(ACTIONS)for g in groups.values()):raise ValueError('complete independent CAL profiles')
        grid=(.0,.25,.5,.75,1.);models={a:ConditionalObserverGeometry(f,shrinkage=a,structural_prior=structural_prior)for a in grid};losses={}
        for shrink,m in models.items():
            accum={w:0. for w in grid}
            for g,rows in sorted(groups.items()):
                s=m.start(g,query,target,expected_model=m.pin());prior=m.predict(s,expected_session=s.pin());y=[rows[a]for a in target]
                for _ in range(2):
                    a=m.choose(s,expected_session=s.pin());s=m.observe(s,rows[a],expected_session=s.pin(),requested_action=a);posterior=m.predict(s,expected_session=s.pin())
                    for w in grid:accum[w]+=_nll(prior+w*(posterior-prior),y)
            for w in grid:losses[shrink,w]=accum[w]/(2*len(groups))
        a,w=min(losses,key=lambda k:(losses[k],k[1],-k[0]));self._model=models[a];self._model_pin=self._model.pin();self.weight=w;self.shrinkage=a;self.cal_loss=losses[a,w];self.null_loss=losses[1.,0.];self._query=query;self._target=target;self._cal=MappingProxyType(source);self._cal_groups=frozenset(groups);self._cal_content=frozenset(contents)
        self._lock=RLock();self._retired=False;self._pin=_pin(('cal-observer-context-v1',self._model_pin,query,target,tuple(sorted(source.items())),a,w,self.cal_loss,self.null_loss));self._sealed=True
    def pin(self):return self._pin
    def _check(self,p):
        if p!=self._pin or self._retired:raise ValueError('current CAL lease required')
        self._model._check(self._model_pin)
    def start(self,group,*,expected_lease):
        with self._lock,self._model._lock:
            self._check(expected_lease)
            if group in self._cal_groups:raise ValueError('CAL group is not independent HELD')
            return CalibratedSession(expected_lease,self._model.start(group,self._query,self._target,expected_model=self._model_pin))
    def _session(self,s,expected_session):
        if type(s)is not CalibratedSession or type(s.base)is not GeometrySession:raise ValueError('current CAL session')
        self._check(s.lease)
        if s.base.model!=self._model_pin or s.base.query!=self._query or s.base.target!=self._target or s.base.group in self._cal_groups or expected_session!=s.pin():raise ValueError('foreign or stale CAL session')
        self._model._session(s.base,s.base.pin())
        if any(p.source in self._cal or p.content in self._cal_content for p in s.base.history):raise ValueError('CAL measurement reused')
    def choose(self,s,*,expected_session):
        with self._lock,self._model._lock:
            self._session(s,expected_session)
            return self._model.choose(s.base,expected_session=s.base.pin())if self.weight else None
    def observe(self,s,measurement,*,expected_session,requested_action):
        with self._lock,self._model._lock:
            self._session(s,expected_session)
            if not self.weight or type(measurement)is not MeasuredDelta or measurement.source in self._cal or measurement.content in self._cal_content:raise ValueError('fresh non-CAL query, nonzero context policy')
            base=self._model.observe(s.base,measurement,expected_session=s.base.pin(),requested_action=requested_action)
            return CalibratedSession(s.lease,base)
    def predict(self,s,*,expected_session):
        with self._lock,self._model._lock:
            self._session(s,expected_session)
            start=self._model.start(s.base.group,s.base.query,s.base.target,expected_model=self._model_pin)
            p0=self._model.predict(start,expected_session=start.pin());p=self._model.predict(s.base,expected_session=s.base.pin());out=frozen(p0+self.weight*(p-p0))
            return ContextForecast(s.lease,expected_session,out,digest_array(out))
    def verify(self,s,receipt,*,expected_session):
        if type(receipt)is not ContextForecast or receipt.execution_permitted is not False or receipt.kind!='inferred-observer-context' or receipt.lease!=self._pin or receipt.session!=expected_session:return False
        with self._lock,self._model._lock:
            try:current=self.predict(s,expected_session=expected_session)
            except ValueError:return False
            return type(receipt.probabilities)is np.ndarray and receipt.probabilities.dtype==np.float64 and receipt.probabilities.shape==current.probabilities.shape and np.isfinite(receipt.probabilities).all() and digest_array(receipt.probabilities)==receipt.payload_pin==current.payload_pin and np.array_equal(receipt.probabilities,current.probabilities)
    def withdraw_cal(self,source,*,expected_lease,expected_source):
        with self._lock,self._model._lock:
            self._check(expected_lease)
            if source not in self._cal or self._cal[source]!=expected_source:raise ValueError('current CAL source required')
            object.__setattr__(self,'_retired',True)
