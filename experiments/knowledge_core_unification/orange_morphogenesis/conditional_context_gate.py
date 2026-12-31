"""M48 prospective measured before-state context gate.
Derived from independently split raw Pair source receipts already used for
chart geometry, not extra factual witnesses. Explicit posture/role annotation
bound to an external trusted registry. Cross-CAL negative contexts enforce
abstention, no class ID at numeric read, no general OOD guarantee.
"""
from dataclasses import dataclass,field
import numpy as np
from .intervention_geometry import _pin,_point,_key,Prediction
from .revision_intervention import Pair
from .conditional_chart import ConditionalOwner
from .conditional_cue import ConditionalCue

@dataclass(frozen=True)
class StateRegistry:
    source_pin:str
    records:tuple
    context_map:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('state-registry.v1',self.source_pin,self.records,self.context_map))
    def current(self):return self._seal==self.digest()


def issue_registry(source_pin,records,context_map):
    def validpin(p):return type(p)is str and len(p)==64 and all(v in '0123456789abcdef' for v in p)
    if not validpin(source_pin):raise ValueError('verified source pin')
    records,context_map=tuple(records),tuple(context_map)
    if not records or len(records)>4096 or any(type(r)is not tuple or len(r)!=3 or type(r[0])is not str or not r[0] or not validpin(r[1]) or type(r[2])is not str or not r[2] for r in records):raise ValueError('declared state registry')
    if len({r[0] for r in records})!=len(records):raise ValueError('source overlap')
    if not context_map or any(type(r)is not tuple or len(r)!=2 or type(r[1])is not str or not r[1] for r in context_map):raise ValueError('declared action contexts')
    for k,v in context_map:_key(k)
    if len({k for k,v in context_map})!=len(context_map):raise ValueError('ambiguous action context')
    o=StateRegistry(source_pin,tuple(sorted(records)),tuple(sorted(context_map)));object.__setattr__(o,'_seal',o.digest());return o


def _score(x,pos,neg):
    p=float(np.linalg.norm(pos-x,axis=1).min());n=float(np.linalg.norm(neg-x,axis=1).min());return (n-p)/max(n+p,1e-12)

@dataclass(frozen=True)
class StateGate:
    owner_pin:str
    registry_pin:str
    context_map:tuple
    models:tuple
    groups:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('conditional-context-gate.v1',self.owner_pin,self.registry_pin,self.context_map,self.models,self.groups))
    def current(self):return self._seal==self.digest()
    def qualify(self,posture,point):
        if not self.current():return False
        x=_point(point)
        for k,pos,neg,threshold in self.models:
            if k==posture:return _score(x,np.asarray(pos),np.asarray(neg))>=threshold
        return False


def fit(owner,registry,fr,cr,*,expected_owner,expected_registry):
    if type(owner)is not ConditionalOwner or not owner.current() or owner.digest()!=expected_owner or type(registry)is not StateRegistry or not registry.current() or registry.digest()!=expected_registry:raise ValueError('trusted current owner and observed context registry')
    fr,cr=tuple(fr),tuple(cr);allrows=fr+cr
    if not fr or not cr or len(allrows)>4096 or any(type(r)is not Pair or len(r.before)!=owner.width for r in allrows):raise ValueError('bounded measured states')
    if len({r.group for r in allrows})!=len(allrows):raise ValueError('split source overlap')
    inv=dict(owner.inventory);dead=set(owner.retired);reg={g:(p,k) for g,p,k in registry.records};observed={}
    for r in allrows:
        p=r.digest();v=reg.get(r.group)
        if inv.get(r.group)!=p or p in dead or v is None or v[0]!=p:raise ValueError('derived source receipt mismatch')
        observed[r.group]=v[1]
    classes=sorted({observed[r.group] for r in fr});models=[]
    for k in classes:
        pos=np.asarray([r.before for r in fr if observed[r.group]==k]);neg=np.asarray([r.before for r in fr if observed[r.group]!=k]);p=[r for r in cr if observed[r.group]==k];n=[r for r in cr if observed[r.group]!=k]
        if min(len(pos),len(neg),len(p),len(n))<3:continue
        pp=[_score(np.asarray(r.before),pos,neg) for r in p];nn=[_score(np.asarray(r.before),pos,neg) for r in n];t=float(max(0.,np.nextafter(max(nn),np.inf)))
        if sum(v>=t for v in pp)<2:continue
        models.append((k,tuple(tuple(map(float,x)) for x in pos),tuple(tuple(map(float,x)) for x in neg),t))
    o=StateGate(expected_owner,expected_registry,registry.context_map,tuple(models),tuple(sorted((r.group,r.digest()) for r in allrows)));object.__setattr__(o,'_seal',o.digest());return o


def read(owner,cue,gate,point,before,*,expected_owner,expected_cue,expected_gate):
    if type(owner)is not ConditionalOwner or not owner.current() or owner.digest()!=expected_owner or type(cue)is not ConditionalCue or not cue.current() or cue.digest()!=expected_cue or type(gate)is not StateGate or not gate.current() or gate.digest()!=expected_gate or gate.owner_pin!=expected_owner:return Prediction('foreign_generation',None)
    k=cue.numeric.route(point);posture=dict(gate.context_map).get(k)
    if posture is None or not gate.qualify(posture,before):return Prediction('uncertain',None)
    out=cue.read(owner,point,before,expected_owner=expected_owner,expected_digest=expected_cue)
    if out.vector is None:return out
    return Prediction('candidate',out.vector,tuple(sorted(set(out.source_pins+tuple(p for g,p in gate.groups)))))
