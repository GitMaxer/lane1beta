"""M84 source-bound candidate physical-field handoff.
Receipt binds actual measured frame, numeric goal, current owner/registry
and complete candidate proof. Requalification at installation, never a
permission to execute real actions or inject output scores.
"""
from dataclasses import dataclass,field as dc_field
from .goal_context_owner import frame,point,read
from .intervention_geometry import _pin
@dataclass(frozen=True)
class FieldReceipt:
    owner_pin:str
    registry_pin:str
    frame_pin:str
    cue_pin:str
    field:tuple
    proof:tuple
    _seal:str|None=dc_field(default=None,init=False,repr=False,compare=False)
    def digest(self):return _pin(('goal-field-receipt.v1',self.owner_pin,self.registry_pin,self.frame_pin,self.cue_pin,self.field,self.proof))
def admit(owner,registry,raw,cue,*,expected_owner,expected_registry):
    p=read(owner,registry,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,strict=True)
    if p.status!='directed_candidate' or p.vector is None or p.execution_permitted:return None
    r=FieldReceipt(expected_owner,expected_registry,_pin(('measured-frame',frame(raw))),_pin(('numeric-goal',point(cue))),p.vector,p.source_pins)
    object.__setattr__(r,'_seal',r.digest());return r
def resolve(owner,registry,receipt,raw,cue,*,expected_owner,expected_registry,expected_receipt):
    if type(receipt)is not FieldReceipt or receipt.owner_pin!=expected_owner or receipt.registry_pin!=expected_registry or receipt._seal!=receipt.digest() or receipt.digest()!=expected_receipt:return None
    try:
        if receipt.frame_pin!=_pin(('measured-frame',frame(raw))) or receipt.cue_pin!=_pin(('numeric-goal',point(cue))):return None
    except ValueError:return None
    p=read(owner,registry,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,strict=True)
    if p.status!='directed_candidate' or p.vector!=receipt.field or p.source_pins!=receipt.proof or p.execution_permitted:return None
    return p.vector
