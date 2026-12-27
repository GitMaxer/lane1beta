"""Phenomenological glial microdomain; normalized states, not molar units."""
import math
from dataclasses import dataclass

@dataclass(frozen=True)
class Domain:
    calcium: float=0.
    glutamate: float=0.
    dserine: float=0.
    energy: float=1.

def step(s, activity, dt=1.):
    if any(not math.isfinite(v) or not 0<=v<=1 for v in (s.calcium,s.glutamate,s.dserine,s.energy,activity)) or not math.isfinite(dt) or dt<0:
        raise ValueError("state")
    def relax(x,y,tau):
        return x+(y-x)*(-math.expm1(-dt/tau))
    g=relax(s.glutamate,activity,20.)
    c=relax(s.calcium,s.glutamate,200.)
    d=relax(s.dserine,s.calcium*s.energy,500.)
    rate=.005+.02*activity
    e=relax(s.energy,.005/rate,1/rate)
    return Domain(c,g,d,e)

def modulation(s):
    """Bounded candidate gain; not a calibrated NMDA receptor model."""
    return 1.+.25*s.dserine
