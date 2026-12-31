"""M99 M-only correction of an installed physical field at a tick boundary.
Requalification from current source, exact same measured frame and cue,
fixed rich dimension and physical synapses, no state rewind. If not
qualified, withdraw using the M89 stock continuation. Single-owner
disposable diagnostic; caller supplies current authenticated generation.
"""
from copy import deepcopy
import math
import numpy as np
import torch
from .goal_field_receipt import FieldReceipt,resolve
from .live_field_lease import physical_image,equal_image,FIXED_FIELDS
from .widened_dendrite import WidenedDendrite

def rebind(lease,owner,registry,receipt,raw,cue,*,expected_owner,expected_registry,expected_receipt,gain):
    if not lease.active:return False
    old=lease.receipt
    if not (len(lease.columns)==len(lease.original)==len(lease.active_owners)):raise ValueError("lease cardinality")
    if (expected_owner,expected_registry)==(old.owner_pin,old.registry_pin):raise ValueError("no source generation change")
    # The previously installed source must no longer be admissible. A
    # valid current lease is not a correction opportunity.
    if resolve(owner,registry,old,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,expected_receipt=old.digest()) is not None:
        raise ValueError('no source generation change')
    if type(receipt)is not FieldReceipt or receipt.frame_pin!=old.frame_pin or receipt.cue_pin!=old.cue_pin:
        lease.close();return False
    f=resolve(owner,registry,receipt,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,expected_receipt=expected_receipt)
    if f is None or np.linalg.norm(f)<=1e-12 or not math.isfinite(gain) or not 0<gain<=2.:
        lease.close();return False
    if not replace_field(lease,f,gain):return False
    lease.receipt=receipt
    return True

def replace_field(lease,f,gain):
    """Internal exact physical replacement after verified source admission."""
    if not lease.active or not (len(lease.columns)==len(lease.original)==len(lease.active_owners)):raise ValueError("invalid active lease cardinality")
    if f is None or np.linalg.norm(f)<=1e-12 or not math.isfinite(gain) or not 0<gain<=2.:
        lease.close();return False
    staged=[]
    for c,d,w in zip(lease.columns,lease.original,lease.active_owners):
        if c.dendrite is not w or type(w)is not WidenedDendrite or not torch.equal(w.w_syn[:,:d.d],d.w_syn) or not torch.equal(w.mask[:d.d],d.mask) or any(not torch.equal(getattr(w,k),getattr(d,k)) for k in FIXED_FIELDS):
            raise ValueError('foreign or changed physical lease owner')
        if len(f)!=w.rich.numel():
            lease.close();return False
        # Construct from the actual current active state; only M changes.
        nxt=deepcopy(w)
        x=torch.tensor(f,dtype=w.rich.dtype,device=w.rich.device)
        n=torch.linalg.vector_norm(x)
        if not bool(torch.isfinite(n)) or float(n)<=1e-12:
            lease.close();return False
        nxt.rich=x/n;nxt.gain=float(gain)
        if not equal_image(physical_image(nxt),physical_image(w)) or not torch.equal(nxt.w_syn,w.w_syn):
            raise AssertionError('M-only transition changed physical continuity')
        staged.append(nxt)
    if len(staged)!=len(lease.columns):raise ValueError('lease cardinality')
    for c,nxt in zip(lease.columns,staged):c.dendrite=nxt
    lease.active_owners=tuple(staged)
    return True
