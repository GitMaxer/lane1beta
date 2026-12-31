"""M209 current physical-context receipt afferent lease, candidate only."""
from dataclasses import dataclass
import numpy as np
import torch
from .live_field_lease import withdraw
from .widened_dendrite import WidenedDendrite
@dataclass
class ContextLease:
    columns:tuple
    original:tuple
    installed:tuple
    receipt:object
    active:bool=True
    def close(self):
        if self.active:
            withdraw(self.columns,self.original,self.installed);self.active=False
        return not self.active
    def enforce(self,memory,cue,context,**kw):
        if not self.active:return False
        p=memory.resolve(self.receipt,cue,context,**kw)
        if p is None:self.close();return False
        if any(c.dendrite is not d for c,d in zip(self.columns,self.installed)):raise ValueError('foreign lease owner')
        return True
def begin(columns,memory,receipt,cue,context,*,seed,gain,pretrained=None,**kw):
    p=memory.resolve(receipt,cue,context,**kw)
    if p is None or p.execution_permitted or np.linalg.norm(p.vector)<=1e-12:return None
    cols=tuple(columns);orig=tuple(c.dendrite for c in cols)
    new=tuple(WidenedDendrite(d,torch.as_tensor(p.vector,dtype=d.w_syn.dtype),seed=seed+i,gain=gain,pretrained=None if pretrained is None else pretrained[i]) for i,d in enumerate(orig))
    for c,d in zip(cols,new):c.dendrite=d
    return ContextLease(cols,orig,new,receipt)

def rebind(lease,memory,receipt,cue,context,*,gain,expected,expected_encoder,expected_receipt):
    """Atomic rich-only rebind after owner-adjudicated explicit source
    revision. Exact cue/context receipt and prior/new generation required.
    """
    from .context_effect_revision import ContextRevision
    from .active_demonstration_authority import valid
    from .context_effect_memory import ContextReceipt
    if type(lease)is not ContextLease or not lease.active or type(receipt)is not ContextReceipt:return False
    r=getattr(memory,'_last_revision',None)
    if type(r)is not ContextRevision or not valid(r,r.digest()) or not r.corrected or r.old_pin!=lease.receipt.memory_pin or r.new_pin!=expected or r.old_source_hash!=lease.receipt.source_hash or r.new_source_hash!=receipt.source_hash or receipt.request_hash!=lease.receipt.request_hash:return False
    p=memory.resolve(receipt,cue,context,expected=expected,expected_encoder=expected_encoder,expected_receipt=expected_receipt)
    if p is None or p.execution_permitted or not 0<gain<=2. or np.linalg.norm(p.vector)<=1e-12:return False
    if any(c.dendrite is not d for c,d in zip(lease.columns,lease.installed)):raise ValueError('foreign lease owner')
    staged=[]
    for d in lease.installed:
        z=torch.as_tensor(p.vector,dtype=d.w_syn.dtype,device=d.w_syn.device)
        if z.shape!=d.rich.shape or not torch.isfinite(z).all():return False
        staged.append(z/torch.linalg.vector_norm(z))
    for d,z in zip(lease.installed,staged):
        d.rich=z.detach().clone();d.gain=float(gain)
    lease.receipt=receipt
    return True
