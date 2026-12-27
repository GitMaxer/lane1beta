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

# Explicit delayed-error API. The historical update() above remains a
# coincident-error baseline, not an event-only eligibility rule.
def observe(s,pre,post_activity,dt=1.):
    """Age and acquire local eligibility before any external teacher or DA."""
    vals=(s.weight,s.anchor,s.fast,s.slow,s.importance,pre,post_activity,dt)
    if not all(map(math.isfinite,vals)) or min(dt,s.importance)<0 or abs(s.weight)>1 or abs(s.anchor)>1 or not 0<=pre<=1 or not 0<=post_activity<=1 or not 0<=s.fast<=1 or not 0<=s.slow<=1:
        raise ValueError("invalid event eligibility")
    target=pre*post_activity
    a=-math.expm1(-dt/20.)
    b=-math.expm1(-dt/500.)
    return Synapse(s.weight,s.anchor,(1-a)*s.fast+a*target,
                   (1-b)*s.slow+b*target,s.importance)

def apply_credit(s,error,modulator,dt=1.,lr=.01,protection=1.,energy=1.):
    """Consume already-acquired local eligibility; never age/rewrite traces.

    The caller owns the physical clock and may invoke at most once per credit
    interval. No credit occurs without stored eligibility (anchor protection
    is a separate explicit term). Error and DA are signed normalized inputs.
    """
    vals=(s.weight,s.anchor,s.fast,s.slow,s.importance,error,modulator,dt,lr,protection,energy)
    if not all(map(math.isfinite,vals)) or min(dt,lr,protection,s.importance)<0 or abs(s.weight)>1 or abs(s.anchor)>1 or abs(error)>1 or abs(modulator)>1 or not 0<=energy<=1 or not 0<=s.fast<=1 or not 0<=s.slow<=1:
        raise ValueError("invalid delayed credit")
    delta=lr*dt*energy*(error*modulator*(.8*s.fast+.2*s.slow)-protection*s.importance*(s.weight-s.anchor))
    if not math.isfinite(delta):
        raise ValueError("credit overflow")
    return Synapse(max(-1.,min(1.,s.weight+delta)),s.anchor,s.fast,s.slow,s.importance)

def step_delayed(s,pre,post_activity,error,modulator,dt=1.,lr=.01,protection=1.,energy=1.):
    """One explicit local-event then external-credit interval."""
    observed=observe(s,pre,post_activity,dt)
    return apply_credit(observed,error,modulator,dt,lr,protection,energy)
