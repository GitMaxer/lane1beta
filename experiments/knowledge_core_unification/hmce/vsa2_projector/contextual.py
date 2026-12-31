"""Non-authoritative input views from stock token hypervectors.

These are alternate observations of the SAME sequence, not independent evidence
or additional HKB charts. No source text, target token, or ontology label enters
their numeric transformation. Preserve the stock VSA64 view as a comparator.
"""
from __future__ import annotations

import numpy as np

STOCK="native_vsa64"
ROLES="relative_role64"
TRANSITIONS="directed_transition64"
JOINT=(STOCK,ROLES,TRANSITIONS)
# Fixed position keys, not trainable label codes. Relative position has 8 slots.
_ROLE_KEYS=np.random.default_rng(20261230).choice((-1.,1.),size=(8,64))


def _unit(v):
    n=np.linalg.norm(v)
    if not np.isfinite(n) or n<=1e-12:
        raise ValueError("unobserved/cancelled view, use stock-only specialist")
    return v/n


def sequence_views(stock, tokens, *, permutation=None):
    """Fixed order-sensitive VSA binding over actual numeric token observations.

    Role view: relative-position bucket binding via elementwise multiplication.
    Transition view: directed pair binding P(v_i) * v_(i+1); P is cyclic
    permutation, so reversed participants don't in general produce the same view.
    Neither view is a certified role parse. Single-token sequences lack an
    observed transition and are intentionally rejected by this joint specialist.
    """
    s=np.asarray(stock,dtype=float); x=np.asarray(tokens,dtype=float)
    if s.shape!=(64,) or x.ndim!=2 or x.shape[1]!=64 or len(x)<2:
        raise ValueError("stock 64D and at least two observed token vectors required")
    if not np.isfinite(s).all() or not np.isfinite(x).all():
        raise ValueError("finite observation required")
    if permutation is not None:
        p=np.asarray(permutation)
        if p.shape!=(len(x),) or p.dtype.kind not in "iu" or not np.array_equal(np.sort(p),np.arange(len(x))):
            raise ValueError("exact token permutation required")
        x=x[p]
    x=np.stack([_unit(v) for v in x])
    bins=np.minimum(7,np.arange(len(x))*8//len(x))
    role=_unit((x*_ROLE_KEYS[bins]).mean(0))
    transitions=_unit((np.roll(x[:-1],1,axis=1)*x[1:]).mean(0))
    return {STOCK:s.copy(),ROLES:role,TRANSITIONS:transitions}
