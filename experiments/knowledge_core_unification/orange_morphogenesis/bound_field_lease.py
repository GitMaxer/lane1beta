"""M108 exact current chart binding at native physical installation.

The trusted process-owned GenerationAuthority owns the current source
snapshot and private plan. Rich coordinates enter a real WidenedDendrite.
On source correction requalify the same frame/cue/chart under the same
namespace, replace M only, or withdraw to native stock continuity.
"""
from dataclasses import dataclass
import numpy as np
import torch
from .goal_generation_authority import GenerationAuthority
from .goal_field_receipt import FieldReceipt
from .live_field_lease import LiveLease
from .live_field_rebind import replace_field
from .widened_dendrite import WidenedDendrite

@dataclass
class BoundLease:
    physical:LiveLease
    authority:GenerationAuthority
    namespace:int
    installed_pin:object
    plan_pin:str
    bound:object
    def close(self):return self.physical.close()
    def enforce(self,raw,cue):
        l=self.physical
        if not l.active:return False
        rec=l.receipt;b=self.bound
        if not self.authority.check_bound(rec,b,raw,cue,installed_pin=self.installed_pin,expected_plan=self.plan_pin,expected_receipt=rec.digest(),expected_bound=b.digest()):
            self.close();return False
        if any(c.dendrite is not d for c,d in zip(l.columns,l.active_owners)):raise ValueError('changed physical owner')
        return True
    def refresh(self,receipt,raw,cue,*,gain):
        l=self.physical
        if not l.active:return False
        p=self.authority.pin()
        if p==self.installed_pin:raise ValueError('source generation has not changed')
        if type(receipt)is not FieldReceipt or receipt.frame_pin!=l.receipt.frame_pin or receipt.cue_pin!=l.receipt.cue_pin:
            self.close();return False
        plan=self.authority.prepare_binding(self.namespace)
        b=self.authority.bind_field(receipt,raw,cue,expected_plan=plan,expected_receipt=receipt.digest())
        if b is None or b.chart!=self.bound.chart or self.authority.pin()!=p:
            self.close();return False
        if not replace_field(l,b.field,gain):return False
        l.receipt=receipt;self.bound=b;self.installed_pin=p;self.plan_pin=plan
        return True

def begin_bound(columns,authority,receipt,raw,cue,*,namespace,seed,gain,pretrained=None):
    if type(authority)is not GenerationAuthority:raise ValueError('trusted current generation owner only')
    if type(receipt)is not FieldReceipt:return None
    columns=tuple(columns);stock=tuple(c.dendrite for c in columns)
    p=authority.pin();plan=authority.prepare_binding(namespace);b=authority.bind_field(receipt,raw,cue,expected_plan=plan,expected_receipt=receipt.digest())
    if b is None or np.linalg.norm(b.field)<=1e-12:return None
    staged=tuple(WidenedDendrite(d,torch.as_tensor(b.field,dtype=d.w_syn.dtype),seed=seed+i,gain=gain,pretrained=None if pretrained is None else pretrained[i]) for i,d in enumerate(stock))
    if authority.pin()!=p:return None
    for c,w in zip(columns,staged):c.dendrite=w
    return BoundLease(LiveLease(columns,stock,staged,receipt),authority,namespace,p,plan,b)
