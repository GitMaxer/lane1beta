"""Research V624: measured rival, matched joint content-step norm.

A teacher's target and actual strongest non-EOS rival are chosen from the
unaltered full pre-update scores.  No inference hook or target lookup.
For d in the old-trace null space, the two-column request has at most the
same Frobenius displacement as the one-column native gain request.
"""
from __future__ import annotations
import math

def competitive_steps(policy,shortfall,slope,gain,*,degenerate=False):
    """Return signed (target,rival) coefficients for one content event."""
    if (policy not in ("target","rival","paired") or not all(math.isfinite(x) for x in (shortfall,slope,gain))
            or gain<=0 or (slope<=0 and not degenerate)):
        raise ValueError("invalid bounded competitive step")
    if shortfall<=0 or degenerate:return 0.,0.
    if policy=="paired":
        a=min(gain/math.sqrt(2.),shortfall/(2.*slope))
        return a,-a
    a=min(gain,shortfall/slope)
    return (a,0.) if policy=="target" else (0.,-a)

def rival_support(target_bounds,rival_bounds,target_score,rival_score):
    """Independent-column full-ball uppers; not joint multi-row feasibility."""
    return dict(target_only_upper=target_bounds["upper"]-rival_score,
                rival_only_upper=target_score-rival_bounds["lower"],
                paired_upper=target_bounds["upper"]-rival_bounds["lower"])
