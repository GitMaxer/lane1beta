"""Phenomenological glial microdomain; normalized states, not molar units.

The prior-state split has an explicit local response lag. A held drive over
several physical milliseconds substeps rather than silently lengthening that
lag; 1 ms reproduces the original contract. This is a fixed-step model, not
an exact semigroup for arbitrary fractional dt or calibrated biology.
"""
import math
from dataclasses import dataclass

@dataclass(frozen=True)
class Domain:
    calcium: float=0.
    glutamate: float=0.
    dserine: float=0.
    energy: float=1.

def _one_step(s,activity,dt):
    def relax(x,y,tau):
        return x+(y-x)*(-math.expm1(-dt/tau))
    g=relax(s.glutamate,activity,20.)
    c=relax(s.calcium,s.glutamate,200.)
    d=relax(s.dserine,s.calcium*s.energy,500.)
    rate=.005+.02*activity
    e=relax(s.energy,.005/rate,1/rate)
    return Domain(c,g,d,e)

def step(s,activity,dt=1.,*,max_step_ms=1.):
    if any(not math.isfinite(v) or not 0<=v<=1 for v in (s.calcium,s.glutamate,s.dserine,s.energy,activity)) or not math.isfinite(dt) or dt<0 or not math.isfinite(max_step_ms) or not 0<max_step_ms<=1:
        raise ValueError("state/time")
    if dt==0: return s
    ratio=dt/max_step_ms
    if not math.isfinite(ratio) or ratio>100000:
        raise ValueError("held interval requires too many substeps")
    count=max(1,math.ceil(ratio))
    for _ in range(count):
        s=_one_step(s,activity,dt/count)
    return s

def modulation(s):
    """Bounded candidate gain; not a calibrated NMDA receptor model."""
    return 1.+.25*s.dserine
