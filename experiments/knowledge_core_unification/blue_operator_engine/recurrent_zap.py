"""Experimental causal physiological feedback for independent ZAP weights.

No answer/token ID enters choose. No memory/knowledge mutation. The caller
must establish page→physical zone map and feedback model on independent
source observations. Unqualified model/map must use the static baseline.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from hashlib import sha256
from .engine import KnowledgeFrame

def freeze(x):
    a=np.asarray(x,dtype='<f8')
    if not np.isfinite(a).all():raise ValueError('finite observed arrays required')
    return np.frombuffer(a.tobytes(),dtype='<f8').reshape(a.shape)

@dataclass(frozen=True)
class PhysicalObservation:
    owner:str
    tick:int
    atp:np.ndarray
    ado:np.ndarray
    load:np.ndarray
    spike_ratio:np.ndarray
    delivery:np.ndarray
    def __post_init__(self):
        if not isinstance(self.owner,str)or not self.owner or type(self.tick)!=int or self.tick<0:raise ValueError('owner and real pre-read clock')
        fields=[freeze(getattr(self,k))for k in ('atp','ado','load','spike_ratio','delivery')]
        if fields[0].ndim!=1 or not fields[0].size or any(x.shape!=fields[0].shape for x in fields):
            raise ValueError('consistent local zone observations')
        if any(np.any(x<0)for x in fields)or any(np.any(x>1)for x in fields[:2]+fields[3:]):raise ValueError('bounded chemistry/spikes/delivery')
        for k,v in zip(('atp','ado','load','spike_ratio','delivery'),fields):object.__setattr__(self,k,v)
    @property
    def availability(self):
        # Bounded instantaneous resource proxy, not learned efficacy.
        return self.atp*(1-self.ado)
    @property
    def features(self):
        return np.stack((self.atp,self.ado,np.log1p(self.load),self.spike_ratio,self.delivery),axis=1)

@dataclass(frozen=True)
class GateDecision:
    source_sha:str
    owner:str
    tick:int
    prior_tick:int|None
    selected:tuple[int,...]
    g:np.ndarray
    charged_work:int
    qualified:bool

class RecurrentZAP:
    """Independent ZAP resource filter with causal feedback state.

    Mapping rows page→physical-zone are caller-declared and must be
    qualified separately. This does not confer learned page semantics.
    No extra observation/selection mutation occurs on evaluation.
    """
    def __init__(self,map_to_zone,costs,*,qualified=False,decay=.5,strength=.5):
        m=np.asarray(map_to_zone,dtype=float);c=np.asarray(costs)
        if m.ndim!=2 or not m.size or not np.isfinite(m).all() or np.any(m<0)or not np.allclose(m.sum(1),1.,atol=1e-12):
            raise ValueError('normalized independent page-zone map')
        if c.shape!=(m.shape[0],)or c.dtype.kind not in 'iu' or np.any(c<=0):raise ValueError('positive declared work caps per page')
        if type(qualified)!=bool or not np.isfinite([decay,strength]).all()or not 0<=decay<1 or strength<0:raise ValueError('invalid controller setup')
        self.mapping=freeze(m);self.costs=np.frombuffer(c.astype('<i8').tobytes(),dtype='<i8')
        self.qualified=qualified;self.decay=float(decay);self.strength=float(strength)
        self._owner=None;self._last=None;self._ema=None
    def observe(self,observation):
        if not isinstance(observation,PhysicalObservation)or observation.atp.shape!=(self.mapping.shape[1],):raise ValueError('zone signature mismatch')
        if self._owner is not None and (observation.owner!=self._owner or observation.tick<=self._last):
            raise ValueError('foreign or nonmonotone observed physical state')
        # Refractory/saturation and chemistry are separate measured signals.
        resource=observation.availability
        saturation=observation.spike_ratio
        # Bounded low-pressure heuristic, not hazard oracle.
        current=resource*(1-saturation)
        ema=current if self._ema is None else self.decay*self._ema+(1-self.decay)*current
        self._owner=observation.owner;self._last=observation.tick;self._ema=freeze(ema)
    def choose(self,frame,base_logits,*,owner,tick,k=3,budget=None,mode='adaptive'):
        if not isinstance(frame,KnowledgeFrame)or type(tick)!=int or tick<0 or not isinstance(owner,str)or not owner:raise ValueError('source, owner, current read clock required')
        z=np.asarray(base_logits,dtype=float)
        if z.shape!=(len(self.costs),)or not np.isfinite(z).all()or type(k)!=int or not 1<=k<=len(z):raise ValueError('invalid base gate')
        if budget is None:budget=int(self.costs.sum())
        if type(budget)!=int or budget<0 or mode not in ('adaptive','static','sham'):raise ValueError('invalid gate mode/cap')
        if self._owner is not None and (owner!=self._owner or self._last>=tick):raise ValueError('no foreign, same-tick or future feedback')
        use=self.qualified and self._ema is not None and mode!='static'
        if use:
            v=self._ema if mode=='adaptive'else np.roll(self._ema,1)
            # Zero-centering removes common-mode gate shift. Same budget and
            # base logits for sham; only measured local feedback association differs.
            z=z+self.strength*(self.mapping@(v-v.mean()))
        ids=[];spent=0
        for i in np.argsort(-z,kind='stable'):
            c=int(self.costs[i])
            if spent+c<=budget:
                ids.append(int(i));spent+=c
            if len(ids)==k:break
        if not ids:raise ValueError('no affordable ZAP page')
        g=np.zeros(len(z));v=z[ids];a=np.exp(v-np.max(v));g[ids]=a/a.sum()
        return GateDecision(frame.identity,owner,tick,self._last,tuple(ids),freeze(g),spent,bool(use))
