"""Research-only local attractor margin gate for repeated CA3 writes."""
from __future__ import annotations
import torch
from .storkey_ca3 import storkey_update

@torch.no_grad()
def gated_storkey(w,xi,*,decay=1.,margin=.25,forced_skip=None):
    if not 0<=margin<=1 or forced_skip is not None and type(forced_skip) is not bool:raise ValueError("invalid bounded local margin gate")
    # Validate same contract even when suppression occurs.
    candidate=storkey_update(w,xi,decay=decay)
    base=w*decay
    local=xi*(base@xi)
    measured=float(local.min())
    skip=measured>=margin if forced_skip is None else forced_skip
    return (base if skip else candidate),skip,measured
