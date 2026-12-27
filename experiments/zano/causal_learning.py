"""Isolated three-factor credit with consolidation; no Flat integration."""
import math
from dataclasses import dataclass

@dataclass(frozen=True)
class Synapse:
    weight: float
    anchor: float
    fast: float = 0.
    slow: float = 0.
    importance: float = 0.

def update(s, pre, post_error, modulator, dt=1., lr=.01, protection=1.):
    vals=(s.weight,s.anchor,s.fast,s.slow,s.importance,pre,post_error,modulator,dt,lr,protection)
    if not all(map(math.isfinite,vals)) or min(dt,lr,protection,s.importance)<0 or abs(s.weight)>1 or abs(s.anchor)>1:
        raise ValueError("invalid credit state")
    target=pre*post_error
    if not math.isfinite(target): raise ValueError("trace overflow")
    a=-math.expm1(-dt/20.)
    b=-math.expm1(-dt/500.)
    fast=(1-a)*s.fast+a*target
    slow=(1-b)*s.slow+b*target
    delta=lr*dt*(modulator*(.8*fast+.2*slow)-protection*s.importance*(s.weight-s.anchor))
    if not math.isfinite(delta): raise ValueError("credit overflow")
    return Synapse(max(-1.,min(1.,s.weight+delta)),s.anchor,fast,slow,s.importance)

def consolidate(s, importance):
    if not math.isfinite(importance) or importance<0: raise ValueError("invalid importance")
    return Synapse(s.weight,s.weight,s.fast,s.slow,importance)
