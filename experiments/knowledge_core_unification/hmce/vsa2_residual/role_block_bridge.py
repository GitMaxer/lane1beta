"""Numeric bridge from source-only orientation candidate to semantic role blocks.

Gold paired supervision and calibrated source candidate use the same schema.
The candidate must carry the exact input receipt and frozen producer/anchor
pins; uncertain or ambiguous orientation never reaches the operator.
No factual or execution authority is conferred by this detached bridge.
"""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import (
    freeze,hashparts
)
from .block_operator import ROLE_SCHEMA


def pin_string(s):
    if type(s) is not str or len(s)!=64 or any(c not in '0123456789abcdef' for c in s):
        raise ValueError('canonical SHA256 receipt required')
    return s


def validate(tokens,spans):
    x=np.asarray(tokens)
    if (x.ndim!=2 or x.shape[1]!=64 or not 3<=len(x)<=128
            or x.dtype.kind not in 'iuf' or not np.isfinite(x).all()
            or np.max(abs(x.astype(float)))>1e6):
        raise ValueError('bounded native token observations')
    x=freeze(x)
    if np.min(np.linalg.norm(x,axis=1))<=1e-12:raise ValueError('zero token vector')
    if type(spans) not in (tuple,list) or len(spans)!=2:raise ValueError('two observed source spans')
    k=tuple(tuple(s) for s in spans)
    if any(len(s)!=2 or any(type(i) is not int for i in s) or not 0<=s[0]<s[1]<=len(x) for s in k):
        raise ValueError('source span bounds')
    if k[0][1]>k[1][0]:raise ValueError('ordered non-overlapping source spans')
    if sum(b-a for a,b in k)>=len(x):raise ValueError('source context required')
    return x,k


def unit(x):
    d=np.linalg.norm(x)
    return x/d if d>1e-12 else np.zeros_like(x)


def input_pin(tokens,spans):
    x,k=validate(tokens,spans)
    return hashparts('hmce2.role-input.v1',x,k)


def arrange_slots(tokens,spans,agent):
    """Arrange source numeric blocks according to supplied orientation."""
    x,k=validate(tokens,spans)
    if type(agent) is not int or agent not in (0,1):raise ValueError('observed role orientation')
    def pooled(a,b):
        q=x[a:b]
        return unit(q.mean(0)+.25*np.mean(np.linspace(-1,1,len(q))[:,None]*q,axis=0))
    p=[pooled(*s) for s in k]
    mask=np.ones(len(x),bool)
    for a,b in k:mask[a:b]=False
    c=x[mask]
    context=(unit(c.mean(0)),unit(np.mean(np.linspace(-1,1,len(c))[:,None]*c,axis=0)))
    return freeze(np.concatenate([p[agent],p[1-agent],*context])/2.)


@dataclass(frozen=True)
class Candidate:
    status:str
    producer_pin:str
    anchor_pin:str
    input_pin:str
    agent:int|None
    patient:int|None
    margin:float
    distance:float


@dataclass(frozen=True,eq=False)
class RoleInput:
    status:str
    schema:str
    vector:np.ndarray|None
    producer_pin:str
    anchor_pin:str
    input_pin:str
    agent:int|None
    patient:int|None
    execution_permitted:bool=False


def from_candidate(tokens,spans,candidate,*,producer_pin,anchor_pin):
    if type(candidate) is not Candidate:raise TypeError('exact source orientation candidate required')
    expected=pin_string(producer_pin);anchor=pin_string(anchor_pin);observed=input_pin(tokens,spans)
    if (candidate.producer_pin,candidate.anchor_pin,candidate.input_pin)!=(expected,anchor,observed):
        return RoleInput('foreign_or_stale_orientation',ROLE_SCHEMA,None,expected,anchor,observed,None,None)
    if candidate.status!='accepted':
        return RoleInput('orientation_uncertain',ROLE_SCHEMA,None,expected,anchor,observed,None,None)
    if (type(candidate.agent) is not int or type(candidate.patient) is not int
            or {candidate.agent,candidate.patient}!={0,1}
            or type(candidate.margin) not in (int,float) or not np.isfinite(candidate.margin)
            or candidate.margin<=0
            or type(candidate.distance) not in (int,float) or not np.isfinite(candidate.distance)
            or candidate.distance<0):
        return RoleInput('invalid_orientation',ROLE_SCHEMA,None,expected,anchor,observed,None,None)
    v=arrange_slots(tokens,spans,candidate.agent)
    return RoleInput('candidate',ROLE_SCHEMA,v,expected,anchor,observed,candidate.agent,candidate.patient)
