"""M173 source-current active demonstration candidate authority.

A witnessed posture can ground a *candidate* transition without knowing its
lexical name. The observed frame does not prove that the demonstrator truly
understood the desired goal. No fact promotion or execution permission.
The caller owns current generation pins and the source acquisition boundary.
"""
from dataclasses import dataclass,field,astuple,replace
import numpy as np
from .goal_context_owner import Evidence,frame,numeric,scores,classify,verify
from .numeric_leaf_support import qualify
from .intervention_geometry import _pin,_key,Prediction

def seal(v):
    object.__setattr__(v,'_seal',v.digest())
    return v

def valid(v,p):
    return v._seal==p==v.digest()

@dataclass(frozen=True)
class ObservedFrame:
    group:str
    participant:str
    role:str
    raw:tuple
    def digest(self):return _pin(('active-observed-frame.v1',astuple(self)))

def observe(group,participant,role,raw):
    if any(type(x)is not str or not x or len(x)>256 for x in (group,participant)) or role not in ('current','demonstration'):
        raise ValueError('canonical observation')
    return ObservedFrame(group,participant,role,frame(raw))

@dataclass(frozen=True)
class FrameRegistry:
    source_pin:str
    rows:tuple
    retired:tuple=()
    _seal:str|None=field(default=None,repr=False,compare=False,init=False)
    def digest(self):return _pin(('active-frame-registry.v1',self.source_pin,tuple(r.digest() for r in self.rows),self.retired))

def register(source_pin,rows):
    rows=tuple(rows)
    if type(source_pin)is not str or len(source_pin)!=64 or any(c not in '0123456789abcdef' for c in source_pin) or not rows or len(rows)>4096:
        raise ValueError('canonical source pin')
    if any(type(r)is not ObservedFrame or observe(r.group,r.participant,r.role,r.raw)!=r for r in rows) or len({r.group for r in rows})!=len(rows):
        raise ValueError('noncanonical observation')
    participants={k:{r.participant for r in rows if r.role==k} for k in ('current','demonstration')}
    if not all(participants.values()) or participants['current']&participants['demonstration']:
        raise ValueError('current/demo sources must be disjoint')
    return seal(FrameRegistry(source_pin,tuple(sorted(rows,key=lambda r:r.group))))

def retire(registry,group,*,expected):
    if type(registry)is not FrameRegistry or not valid(registry,expected) or group in registry.retired or group not in {r.group for r in registry.rows}:
        raise ValueError('unavailable observation')
    return seal(replace(registry,retired=tuple(sorted(registry.retired+(group,)))))

@dataclass(frozen=True)
class DemonstrationReceipt:
    owner_pin:str
    chart_registry_pin:str
    frame_registry_pin:str
    request_pin:str
    current_group:str
    demonstration_groups:tuple
    field:tuple
    proof:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('active-demonstration-receipt.v1',self.owner_pin,self.chart_registry_pin,self.frame_registry_pin,self.request_pin,self.current_group,self.demonstration_groups,self.field,self.proof))

class DemonstrationAuthority:
    """Immutable generation view. Resolve against caller's *current* pins."""
    def __init__(self,owner,registry,evidence,frames,*,expected_owner,expected_registry,expected_frames):
        verify(owner,registry,expected_owner,expected_registry)
        evidence=tuple(evidence)
        if any(type(e)is not Evidence for e in evidence) or len(evidence)!=len(registry.rows) or {e.group:e.digest() for e in evidence}!=dict(registry.rows):
            raise ValueError('not full chart evidence')
        if type(frames)is not FrameRegistry or not valid(frames,expected_frames):
            raise ValueError('not current frames')
        fit_people={e.participant for e in evidence};fit_groups={e.group for e in evidence}
        if any(r.participant in fit_people or r.group in fit_groups for r in frames.rows):
            raise ValueError('observation overlaps chart sources')
        self.owner,self.registry,self.frames=owner,registry,frames
        self.pins=(expected_owner,expected_registry,expected_frames)
    def _physical(self,raw):
        o=self.owner;b,g=numeric(raw,o.width);a,m,s=classify(g,o.geom)
        if not qualify(o.state_gate,m,s):return None,b
        gs,rs=scores(g,o.geom),scores(b,o.raw)
        plausible={z for z,l,h in o.lower if gs[z]>=l and rs[z]>=h}
        return a if plausible=={a} else None,b
    def admit(self,request,current_group,demo_groups,*,expected_owner,expected_registry,expected_frames):
        """request is observed BPE sequence, binding only, not a meaning claim."""
        if self.pins!=(expected_owner,expected_registry,expected_frames):return None
        try:
            verify(self.owner,self.registry,expected_owner,expected_registry)
            if not valid(self.frames,expected_frames):return None
            req=_pin(('observed-request',_key(request)))
        except ValueError:return None
        if type(current_group)is not str or type(demo_groups)is not tuple or not 1<=len(demo_groups)<=3 or any(type(g)is not str for g in demo_groups) or len(set(demo_groups))!=len(demo_groups):return None
        inv={r.group:r for r in self.frames.rows};ids=(current_group,)+demo_groups
        if any(g in self.frames.retired or g not in inv for g in ids):return None
        cur=inv[current_group];demo=tuple(inv[g] for g in demo_groups)
        if cur.role!='current' or any(r.role!='demonstration' for r in demo) or len({r.participant for r in (cur,)+demo})!=len(ids):return None
        a,b=self._physical(cur.raw);goals={self._physical(r.raw)[0] for r in demo}
        if a is None or None in goals or len(goals)!=1:return None
        z=next(iter(goals));o=self.owner;dead=set(o.retired)
        if a==z or dead&set(o.global_groups):return None
        c=next((c for c in o.charts if (c.state,c.goal)==(a,z)),None)
        if c is None or dead&set(c.groups):return None
        chart_rows=dict(self.registry.rows)
        proof=tuple(sorted({chart_rows[g] for g in set(o.global_groups+c.groups)}|{inv[g].digest() for g in ids}))
        return seal(DemonstrationReceipt(*self.pins,req,current_group,demo_groups,tuple(map(float,c.predict(b))),proof))
    def resolve(self,receipt,request,current_group,demo_groups,*,expected_receipt,expected_owner,expected_registry,expected_frames):
        if type(receipt)is not DemonstrationReceipt or not valid(receipt,expected_receipt):return None
        r=self.admit(request,current_group,demo_groups,expected_owner=expected_owner,expected_registry=expected_registry,expected_frames=expected_frames)
        if r is None or r!=receipt or r.digest()!=expected_receipt:return None
        return Prediction('demonstrated_candidate',r.field,r.proof)
