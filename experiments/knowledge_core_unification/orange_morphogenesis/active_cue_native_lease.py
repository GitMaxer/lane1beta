"""M182 diagnostic source-current afferents for an acquired cue."""
from dataclasses import dataclass
import numpy as np
import torch
from .live_field_lease import withdraw
from .widened_dendrite import WidenedDendrite

@dataclass
class ActiveCueLease:
    columns:tuple
    original:tuple
    installed:tuple
    receipt:object
    active:bool=True
    def close(self):
        if self.active:
            withdraw(self.columns,self.original,self.installed)
            self.active=False
        return not self.active
    def enforce(self,memory,request,current_groups,**kw):
        if not self.active:return False
        p=memory.resolve(self.receipt,request,current_groups,**kw)
        if p is None:self.close();return False
        if any(c.dendrite is not d for c,d in zip(self.columns,self.installed)):raise ValueError('foreign lease owner')
        return True

def begin(columns,memory,receipt,request,current_groups,*,seed,gain,pretrained=None,**kw):
    p=memory.resolve(receipt,request,current_groups,**kw)
    if p is None or p.execution_permitted or np.linalg.norm(p.vector)<=1e-12:return None
    cols=tuple(columns);original=tuple(c.dendrite for c in cols)
    new=tuple(WidenedDendrite(d,torch.as_tensor(p.vector,dtype=d.w_syn.dtype),seed=seed+i,gain=gain,pretrained=None if pretrained is None else pretrained[i]) for i,d in enumerate(original))
    for c,d in zip(cols,new):c.dendrite=d
    return ActiveCueLease(cols,original,new,receipt)
