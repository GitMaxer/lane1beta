"""M52 research adapter: one raw measured pre-frame derives both the
effect chart input and an independent physical context representation.
Training frame digest is bound to the same current Pair and external
annotation registry; derived input is not a second independent witness.
"""
from dataclasses import dataclass,field
import numpy as np
from .benchmark_hapt_effects import vector
from .benchmark_sensor_state_geometry import feature
from .conditional_chart import ConditionalOwner
from .conditional_cue import ConditionalCue
from .conditional_context_gate import _score
from .intervention_geometry import _pin,_key,Prediction
from .revision_intervention import Pair

def frame(x):
    a=np.asarray(x,float)
    if a.ndim!=2 or a.shape[1]!=6 or not 8<=len(a)<=1024 or not np.isfinite(a).all() or np.max(abs(a))>1000:raise ValueError('bounded measured inertial frame')
    return tuple(tuple(map(float,row)) for row in a)
def frame_pin(x):return _pin(('inertial-frame.v1',frame(x)))
def validpin(p):return type(p)is str and len(p)==64 and all(v in '0123456789abcdef' for v in p)

@dataclass(frozen=True)
class FrameRegistry:
    source_pin:str
    records:tuple
    contexts:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('coupled-frame-registry.v1',self.source_pin,self.records,self.contexts))
    def current(self):return self._seal==self.digest()

def issue_registry(source_pin,records,contexts):
    records,contexts=tuple(records),tuple(contexts)
    if not validpin(source_pin) or not records or len(records)>4096 or any(type(r)is not tuple or len(r)!=4 or type(r[0])is not str or not r[0] or not validpin(r[1]) or not validpin(r[2]) or type(r[3])is not str or not r[3] for r in records):raise ValueError('external frame registry')
    if len({r[0] for r in records})!=len(records) or not contexts or any(type(r)is not tuple or len(r)!=2 or type(r[1])is not str or not r[1] for r in contexts):raise ValueError('unique frame/context')
    for k,v in contexts:_key(k)
    if len({k for k,v in contexts})!=len(contexts):raise ValueError('unique context')
    o=FrameRegistry(source_pin,tuple(sorted(records)),tuple(sorted(contexts)));object.__setattr__(o,'_seal',o.digest());return o

@dataclass(frozen=True)
class CoupledGate:
    owner_pin:str
    registry_pin:str
    width:int
    mode:str
    contexts:tuple
    models:tuple
    dependencies:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('coupled-sensor-state.v1',self.owner_pin,self.registry_pin,self.width,self.mode,self.contexts,self.models,self.dependencies))
    def current(self):return self._seal==self.digest()

def fit(owner,registry,fr,cr,mode,*,expected_owner,expected_registry):
    if type(owner)is not ConditionalOwner or not owner.current() or owner.digest()!=expected_owner or type(registry)is not FrameRegistry or not registry.current() or registry.digest()!=expected_registry or mode not in ('boundary_state','raw_motion','relative_motion'):raise ValueError('current owner/registry/mode')
    fr,cr=tuple(fr),tuple(cr);allrows=fr+cr
    if not fr or not cr or len(allrows)>4096 or len({r.group for r,x in allrows})!=len(allrows):raise ValueError('disjoint bounded FIT/CAL')
    inv=dict(owner.inventory);dead=set(owner.retired);reg={g:(p,raw,k) for g,p,raw,k in registry.records};observed={};features={};deps=[]
    for r,x in allrows:
        raw=np.asarray(frame(x));p=r.digest();v=reg.get(r.group)
        if type(r)is not Pair or inv.get(r.group)!=p or p in dead or v is None or v[:2]!=(p,frame_pin(raw)) or vector(raw,raw,owner.width,mode)!=r.before:raise ValueError('raw frame does not match independently pinned current pair')
        features[r.group]=feature(raw,'gravity_dynamic');observed[r.group]=v[2];deps.append((r.group,p))
    models=[]
    for k in sorted({observed[r.group] for r,x in fr}):
        pos=np.asarray([features[r.group] for r,x in fr if observed[r.group]==k]);neg=np.asarray([features[r.group] for r,x in fr if observed[r.group]!=k])
        pp=[features[r.group] for r,x in cr if observed[r.group]==k];nn=[features[r.group] for r,x in cr if observed[r.group]!=k]
        if min(len(pos),len(neg),len(pp),len(nn))<3:continue
        t=float(max(0.,np.nextafter(max(_score(x,pos,neg) for x in nn),np.inf)))
        if sum(_score(x,pos,neg)>=t for x in pp)<2:continue
        models.append((k,tuple(tuple(map(float,x)) for x in pos),tuple(tuple(map(float,x)) for x in neg),t))
    o=CoupledGate(expected_owner,expected_registry,owner.width,mode,registry.contexts,tuple(models),tuple(sorted(deps)));object.__setattr__(o,'_seal',o.digest());return o

def read(owner,cue,gate,point,raw,*,expected_owner,expected_cue,expected_gate,expected_registry):
    if type(owner)is not ConditionalOwner or not owner.current() or owner.digest()!=expected_owner or type(cue)is not ConditionalCue or not cue.current() or cue.digest()!=expected_cue or type(gate)is not CoupledGate or not gate.current() or gate.digest()!=expected_gate or gate.owner_pin!=expected_owner or gate.registry_pin!=expected_registry:return Prediction('foreign_generation',None)
    try:x=np.asarray(frame(raw));state=feature(x,'gravity_dynamic');before=vector(x,x,gate.width,gate.mode)
    except ValueError:return Prediction('uncertain',None)
    k=cue.numeric.route(point);posture=dict(gate.contexts).get(k);model=next((v for v in gate.models if v[0]==posture),None)
    if model is None:return Prediction('uncertain',None)
    _,pos,neg,t=model
    if _score(state,np.asarray(pos),np.asarray(neg))<t:return Prediction('uncertain',None)
    out=cue.read(owner,point,before,expected_owner=expected_owner,expected_digest=expected_cue)
    if out.vector is None:return out
    # Raw frame registry is independently pinned at current read but derived
    # context evidence is counted once: union of same existing source pairs.
    return Prediction('candidate',out.vector,tuple(sorted(set(out.source_pins+tuple(p for g,p in gate.dependencies)))))
