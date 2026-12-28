"""Research-only magnitude updates for actual signed recurrent synapses."""
from __future__ import annotations
import math
import torch

def rate_changes(e,i,e_target,i_target,alpha,mode):
    if any(not math.isfinite(x) or not 0<=x<=1 for x in (e,i,e_target,i_target)) or not math.isfinite(alpha) or not 0<=alpha<=10:raise ValueError("invalid bounded rates or gain")
    if mode=="cross":
        # Naming post <- pre. Eq. (1) Maryada et al.; rates are
        # dimensionless per-tick fractions, not paper's chip rates.
        return dict(ee=alpha*e*(i_target-i),ei=-alpha*i*(i_target-i),
                    ie=-alpha*e*(e_target-e),ii=alpha*i*(e_target-e))
    if mode=="self":
        return dict(ee=alpha*e*(e_target-e),ei=-alpha*i*(e_target-e),
                    ie=alpha*e*(i_target-i),ii=-alpha*i*(i_target-i))
    raise ValueError("unknown homeostatic rule")

@torch.no_grad()
def apply_native_magnitude(syn,delta):
    if not math.isfinite(delta) or abs(delta)>1:raise ValueError("invalid bounded magnitude change")
    polarity=1. if syn.cfg.sign=="exc" else -1.
    before=syn.w_slow.clone();mask=syn._mutable_weight_mask();lo,hi=syn._slow_weight_bounds()
    candidate=(before+polarity*delta).clamp(lo,hi)
    out=torch.where(mask,candidate,before)
    if not bool(torch.isfinite(out).all()) or bool((out[syn.mask]*polarity<0).any()):raise ValueError("native polarity violation")
    syn.w_slow.copy_(out)
    return int((out!=before).sum())
