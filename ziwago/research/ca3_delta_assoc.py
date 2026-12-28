"""Research-only normalized residual write on native CA3 association matrix."""
from __future__ import annotations
import math
import torch

@torch.no_grad()
def delta_assoc(w,key,value,*,eta=1.,decay=1.):
    if (w.ndim!=2 or w.shape[0]!=w.shape[1] or len(w)<2 or key.shape!=(len(w),) or value.shape!=(len(w),)
        or any(x.dtype!=torch.float32 or x.device.type!="cpu" or not bool(torch.isfinite(x).all()) for x in (w,key,value))
        or bool(w.diag().count_nonzero()) or not bool((w.abs()<=1).all())
        or not bool(((key==1)|(key==-1)).all()) or not bool(((value==1)|(value==-1)).all())
        or not math.isfinite(eta) or not 0<=eta<=1 or not math.isfinite(decay) or not 0<decay<=1):
        raise ValueError("finite native zero-diagonal bipolar association required")
    base=w*decay
    residual=value-base@key
    # Row-local denominator excludes the forbidden diagonal coordinate.
    # Bipolar x gives sum_{j!=i} x_j^2 = N-1 for every row.
    change=eta*torch.outer(residual,key)/(len(w)-1)
    change.fill_diagonal_(0.)
    out=(base+change).clamp(-1.,1.)
    if not bool(torch.isfinite(out).all()) or bool(out.diag().count_nonzero()):raise ValueError("candidate failed native bounds")
    return out
