"""M185 rich-only native lease revision."""
import numpy as np
import torch
from .active_cue_native_lease import ActiveCueLease

def rebind(lease,memory,revision,receipt,request,current_groups,*,gain,expected,expected_encoder,expected_receipt):
    """Atomic rich-only correction, without changing physical state or Theta.
    Caller supplies the explicit validated revision and current memory owner.
    No unqualified/retired field may continue past this tick boundary.
    """
    from .active_cue_revision import RevisionReceipt
    from .active_demonstration_authority import valid
    from .intervention_geometry import _pin
    if type(lease)is not ActiveCueLease or not lease.active:return False
    if type(revision)is not RevisionReceipt or not valid(revision,revision.digest()) or revision.old_pin!=lease.receipt.memory_pin or revision.new_pin!=expected or revision.request!=request or receipt.current_groups!=lease.receipt.current_groups or current_groups!=lease.receipt.current_groups or lease.receipt.request_pin!=_pin(('observed-request',request)):
        return False
    p=memory.resolve(receipt,request,current_groups,expected=expected,expected_encoder=expected_encoder,expected_receipt=expected_receipt)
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
