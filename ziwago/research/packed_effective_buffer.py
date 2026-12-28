"""Research-only compact effective weight into an existing native work buffer."""
from __future__ import annotations
import math
import torch

def effective_into(state,buffer,slow,fast,mask,gain,*,verify_mask=True):
    if verify_mask:state.validate(mask)
    if buffer.shape!=state.shape or slow.shape!=state.shape or fast.shape!=state.shape or buffer.dtype!=torch.float32 or slow.dtype!=buffer.dtype or fast.dtype!=buffer.dtype or buffer.device.type!="cpu" or not math.isfinite(gain) or buffer.data_ptr() in (slow.data_ptr(),fast.data_ptr()):
        raise ValueError("invalid native effective work buffer")
    if bool((state.active<=0).any() or (state.inactive<=0).any() or (state.values<=0).any()):raise ValueError("invalid native resource")
    buffer.copy_(slow).add_(fast).mul_(mask)
    if len(state.indices):
        keep=mask.flatten()[state.indices];ix=state.indices[keep];values=state.values[keep]
        updates=buffer.flatten()[ix].clone().mul_(values)
        buffer.mul_(state.active[None,:]);buffer.flatten()[ix]=updates
    else:buffer.mul_(state.active[None,:])
    return buffer.mul_(gain)
