"""Research-only bounded global inhibitory matrix for actual native CA3 recall."""
from __future__ import annotations
import math
import torch

def inhibitory_matrix(w,strength):
    if w.ndim!=2 or w.shape[0]!=w.shape[1] or not torch.isfinite(w).all() or bool(w.diag().count_nonzero()) or not torch.equal(w,w.T) or not math.isfinite(strength) or not 0<=strength<=2:
        raise ValueError("invalid native CA3 matrix")
    # Uniform off-diagonal coupling. This is bipolar attractor-wide bias,
    # not a literal spiking inhibitory interneuron model.
    v=(w-strength/max(1,len(w))).clamp(-1.,1.);v.fill_diagonal_(0.)
    return v
