import math
import torch
from torch.nn.functional import normalize

def gate(native, sensory, ach, *, enabled=True, cap=math.pi/3):
    """Detached sensory-path policy, not a memory address or a learned model."""
    if type(enabled) is not bool or not math.isfinite(float(ach)) or not 0 <= ach <= 1:
        raise ValueError("invalid admitted ACh")
    if not math.isfinite(cap) or not 0 < cap <= math.pi/2:
        raise ValueError("invalid angle cap")
    if native.shape != (64,) or sensory.shape != (64,) or not torch.isfinite(native).all() or not torch.isfinite(sensory).all() or min(float(native.norm()),float(sensory.norm())) <= 1e-8:
        raise ValueError("invalid query inputs")
    n,s=normalize(native,dim=0),normalize(sensory,dim=0)
    cosine=float(torch.dot(n,s).clamp(-1,1))
    tangent=s-cosine*n
    length=float(tangent.norm())
    # No evidential tangent at parallel or antipodal endpoints. Preserve anchor,
    # never invent arbitrary direction for an antipodal residual.
    if length <= 1e-6:
        return n,0.0
    angle=min(cap,math.acos(cosine)*(0.25+0.5*ach if enabled else 0.5))
    return normalize(math.cos(angle)*n+math.sin(angle)*tangent/length,dim=0),angle
