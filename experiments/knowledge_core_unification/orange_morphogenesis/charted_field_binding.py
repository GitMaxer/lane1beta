"""M104 source-current same-dimensional binding of a rich physical field.

A verified directed chart supplies a stable context isometry (signed
coordinate permutation); the source-dependent field carries the actual
measured effect. No chart one-hot channels, no output/readout control.
New source generation invalidates receipts/plan but preserves coordinate
geometry for that same chart and namespace. Diagnostic, not runtime.
"""
from dataclasses import dataclass,field,astuple
from hashlib import sha256
import numpy as np
from .goal_context_owner import verify
from .goal_field_receipt import resolve
from .intervention_geometry import _pin

@dataclass(frozen=True)
class Isometry:
    state:str
    goal:str
    permutation:tuple
    signs:tuple
    proof:tuple
    def encode(self,x):
        a=np.asarray(x,float);return tuple(map(float,a[list(self.permutation)]*self.signs))
    def inverse(self,x):
        a=np.asarray(x,float);z=np.empty_like(a);z[list(self.permutation)]=a*self.signs;return tuple(map(float,z))

@dataclass(frozen=True)
class BindingPlan:
    owner_pin:str
    registry_pin:str
    namespace:int
    width:int
    maps:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('chart-physical-binding.v1',self.owner_pin,self.registry_pin,self.namespace,self.width,tuple(astuple(m) for m in self.maps)))

@dataclass(frozen=True)
class BoundField:
    plan_pin:str
    source_receipt_pin:str
    chart:tuple
    field:tuple
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('chart-physical-field.v1',self.plan_pin,self.source_receipt_pin,self.chart,self.field))

def seal(o):object.__setattr__(o,'_seal',o.digest());return o

def prepare(owner,registry,*,expected_owner,expected_registry,namespace):
    verify(owner,registry,expected_owner,expected_registry)
    if type(namespace)is not int or not 0<=namespace<2**63:raise ValueError('stable bounded physical coordinate namespace')
    inv=dict(registry.rows);maps=[]
    for c in owner.charts:
        key=f'directed:{c.state}:{c.goal}' if ':' not in c.state and ':' not in c.goal else 'directed.v2:'+_pin((c.state,c.goal))
        rand=np.random.Generator(np.random.PCG64(int.from_bytes(sha256(f'{namespace}:{key}'.encode()).digest()[:8],'little')))
        p=tuple(map(int,rand.permutation(owner.width)));s=tuple(map(int,rand.choice((-1.,1.),size=owner.width)))
        proof=tuple(sorted(inv[g] for g in c.groups))
        maps.append(Isometry(c.state,c.goal,p,s,proof))
    return seal(BindingPlan(expected_owner,expected_registry,namespace,owner.width,tuple(maps)))

def valid_plan(plan,owner,registry,op,rp,pp):
    if type(plan)is not BindingPlan or plan.owner_pin!=op or plan.registry_pin!=rp or plan._seal!=plan.digest() or plan.digest()!=pp:return False
    # Must be the canonical plan for this current owner, not a caller
    # supplied arbitrary geometry carrying a re-sealed digest.
    try:return plan==prepare(owner,registry,expected_owner=op,expected_registry=rp,namespace=plan.namespace)
    except ValueError:return False

def bind(plan,owner,registry,receipt,raw,cue,*,expected_owner,expected_registry,expected_plan,expected_receipt):
    if not valid_plan(plan,owner,registry,expected_owner,expected_registry,expected_plan):return None
    v=resolve(owner,registry,receipt,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,expected_receipt=expected_receipt)
    return _bind_verified(plan,receipt,v,expected_plan,expected_receipt)

def _bind_verified(plan,receipt,v,plan_pin,receipt_pin):
    if v is None or len(v)!=plan.width:return None
    options=[m for m in plan.maps if set(m.proof)<=set(receipt.proof)]
    if len(options)!=1:return None
    m=options[0];z=m.encode(v)
    return seal(BoundField(plan_pin,receipt_pin,(m.state,m.goal),z))

def requalify(plan,owner,registry,receipt,bound,raw,cue,*,expected_owner,expected_registry,expected_plan,expected_receipt,expected_bound):
    if type(bound)is not BoundField or bound._seal!=bound.digest() or bound.digest()!=expected_bound:return None
    canonical=bind(plan,owner,registry,receipt,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,expected_plan=expected_plan,expected_receipt=expected_receipt)
    return bound.field if bound==canonical else None
