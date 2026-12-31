"""M86 disposable native field installation, receipt requalified immediately
before constructing all widened dendrites. No direct Mesh, logits, or
external actuation. Return unchanged stock on rejected receipt.
"""
import numpy as np
import torch
from .goal_field_receipt import resolve
from .widened_dendrite import WidenedDendrite

def install(columns,owner,registry,receipt,raw,cue,*,expected_owner,expected_registry,expected_receipt,seed,gain,pretrained=None):
    original=tuple(c.dendrite for c in columns)
    field=resolve(owner,registry,receipt,raw,cue,expected_owner=expected_owner,expected_registry=expected_registry,expected_receipt=expected_receipt)
    if field is None or np.linalg.norm(field)<=1e-12:return False,original
    # Stage all owners before replacing one. No partial installation.
    staged=[]
    for i,d in enumerate(original):
        p=None if pretrained is None else pretrained[i]
        staged.append(WidenedDendrite(d,torch.as_tensor(field,dtype=d.w_syn.dtype),seed=seed+i,gain=gain,pretrained=p))
    for c,d in zip(columns,staged):c.dendrite=d
    return True,original
