"""M401: an inferred rank-2 graph proposes two-hop observation routes.
Only current rank-qualified geometry supplies the plan. No external
endpoint labels, no action execution. FIT/CAL source manifests must equal
the ones that qualified the graph, including their roles. Calibrated
probabilistic output is a derived hypothesis; withdrawal of graph evidence
invalidates all derived responses. Rank3 inverse-only does not imply a
two-hop path and is refused.
"""
from dataclasses import dataclass
from threading import RLock
import numpy as np
from .active_observer_context import ACTIONS,_pin
from .ranked_transition_discovery import RankedTransitionDiscovery,RankedGraphHypothesis
from .anonymous_transition_discovery import profiles
from .adaptive_transition_graph_prior import learned_strength,channel_prior
from .calibrated_observer_geometry import CalibratedObserverGeometry,ContextForecast

@dataclass(frozen=True)
class InferredCompositionPlan:
    graph:str
    target:int
    query:tuple
    anonymous_path:tuple
    execution_permitted:bool=False
    def pin(self):return _pin((self.graph,self.target,self.query,self.anonymous_path,self.execution_permitted))

def compose_plan(owner,receipt,target,*,expected_graph):
    if type(owner)is not RankedTransitionDiscovery or type(receipt)is not RankedGraphHypothesis or receipt.rank!=2 or type(target)is not int or target not in ACTIONS or not owner.verify(receipt,expected_lease=expected_graph):raise ValueError('current rank2 graph hypothesis required')
    edges={a:(s,t)for a,s,t in receipt.anonymous_edges};s,t=edges[target];mid=next(v for v in {v for x in edges.values()for v in x}if v not in (s,t));inverse={p:a for a,p in edges.items()}
    return InferredCompositionPlan(expected_graph,target,(inverse[s,mid],inverse[mid,t]),(s,mid,t))

@dataclass(frozen=True)
class ComposedForecast:
    lease:str
    plan:str
    underlying:ContextForecast
    execution_permitted:bool=False

class CompositionalGraphForecast:
    def __setattr__(self,key,value):
        if getattr(self,'_sealed',False):raise AttributeError('immutable derived composition')
        object.__setattr__(self,key,value)
    def __delattr__(self,key):
        if getattr(self,'_sealed',False):raise AttributeError('immutable derived composition')
        object.__delattr__(self,key)
    def __init__(self,owner,receipt,fit,cal,target,*,expected_graph):
        if type(owner)is not RankedTransitionDiscovery:raise ValueError('ranked graph owner')
        with owner._lock:
            plan=compose_plan(owner,receipt,target,expected_graph=expected_graph);f,c=tuple(fit),tuple(cal);_,_,fs,_=profiles(f);_,_,cs,_=profiles(c)
            if fs!=owner._fit_sources or cs!=owner._cal_sources:raise ValueError('exact FIT/CAL graph source manifests required')
            strength,_=learned_strength(f,receipt.anonymous_edges);model=CalibratedObserverGeometry(f,c,plan.query,(target,),structural_prior=channel_prior(receipt.anonymous_edges,strength))
            self._owner=owner;self._receipt=receipt;self.plan=plan;self._model=model;self._strength=tuple(map(float,strength));self._lock=RLock();self._pin=_pin(('composition-forecast-v1',expected_graph,plan.pin(),model.pin(),self._strength));self._sealed=True
    def pin(self):return self._pin
    def _check(self,p):
        if p!=self._pin or not self._owner.verify(self._receipt,expected_lease=self.plan.graph):raise ValueError('current composition graph required')
    def start(self,group,*,expected_lease):
        with self._owner._lock,self._lock:
            self._check(expected_lease);return self._model.start(group,expected_lease=self._model.pin())
    def choose(self,s,*,expected_lease,expected_session):
        with self._owner._lock,self._lock:
            self._check(expected_lease);return self._model.choose(s,expected_session=expected_session)
    def observe(self,s,measurement,*,expected_lease,expected_session,requested_action):
        with self._owner._lock,self._lock:
            self._check(expected_lease);return self._model.observe(s,measurement,expected_session=expected_session,requested_action=requested_action)
    def predict(self,s,*,expected_lease,expected_session):
        with self._owner._lock,self._lock:
            self._check(expected_lease);r=self._model.predict(s,expected_session=expected_session);return ComposedForecast(self._pin,self.plan.pin(),r)
    def verify(self,s,r,*,expected_lease,expected_session):
        if type(r)is not ComposedForecast or r.execution_permitted is not False or r.lease!=self._pin or r.plan!=self.plan.pin():return False
        with self._owner._lock,self._lock:
            try:self._check(expected_lease)
            except ValueError:return False
            return self._model.verify(s,r.underlying,expected_session=expected_session)
