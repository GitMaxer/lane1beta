"""M176 candidate-only native afferent lease for current transcript proof.
Requalification immediately before installation and at a physical tick
boundary; stale proof removes only extra input, retaining accumulated dynamics.
"""
from dataclasses import dataclass
import numpy as np
import torch
from .demonstration_transcript import resolve
from .live_field_lease import withdraw
from .widened_dendrite import WidenedDendrite

@dataclass
class TranscriptLease:
    columns:tuple
    original:tuple
    installed:tuple
    receipt:object
    active:bool=True
    def close(self):
        if self.active:
            withdraw(self.columns,self.original,self.installed);self.active=False
        return not self.active
    def enforce(self,authority,request,current_groups,observation_groups,**kw):
        if not self.active:return False
        p=resolve(authority,self.receipt,request,current_groups,observation_groups,**kw)
        if p is None:self.close();return False
        if any(c.dendrite is not d for c,d in zip(self.columns,self.installed)):raise ValueError('foreign native owner')
        return True

def begin(columns,authority,receipt,request,current_groups,observation_groups,*,seed,gain,pretrained=None,**kw):
    p=resolve(authority,receipt,request,current_groups,observation_groups,**kw)
    if p is None or p.execution_permitted or np.linalg.norm(p.vector)<=1e-12:return None
    cols=tuple(columns);original=tuple(c.dendrite for c in cols);new=[]
    for i,d in enumerate(original):
        w=None if pretrained is None else pretrained[i]
        new.append(WidenedDendrite(d,torch.as_tensor(p.vector,dtype=d.w_syn.dtype),seed=seed+i,gain=gain,pretrained=w))
    for c,d in zip(cols,new):c.dendrite=d
    return TranscriptLease(cols,original,tuple(new),receipt)
