"""Experimental per-neuron plasticity budget, independent of native Flat."""
import math

def reserve(load, observed, alpha=.05):
    if any(not math.isfinite(v) or not 0<=v<=1 for v in (load,observed,alpha)):
        raise ValueError("load")
    return (1-alpha)*load+alpha*observed

def allocate(delta, utility, energy, forecast, cost=.1, reserve_fraction=.5):
    """Greedy fractional allocation under a hard energy budget.
    Utility is benefit per unit of weight change; stable ties by edge index.
    """
    delta,utility=tuple(delta),tuple(utility)
    if len(delta)!=len(utility) or any(not math.isfinite(v) or abs(v)>2 for v in delta):
        raise ValueError("delta")
    if any(not math.isfinite(v) or v<0 for v in utility):
        raise ValueError("utility")
    if any(not math.isfinite(v) or not 0<=v<=1 for v in (energy,forecast,reserve_fraction)) or not math.isfinite(cost) or cost<=0:
        raise ValueError("budget")
    budget=max(0.,energy-reserve_fraction*forecast)
    remaining=budget
    out=[0.]*len(delta)
    for i in sorted(range(len(delta)),key=lambda i:(-utility[i],i)):
        if utility[i]==0: continue
        amount=min(abs(delta[i]),remaining/cost)
        out[i]=math.copysign(amount,delta[i])
        remaining=max(0.,remaining-cost*amount)
    return tuple(out),budget-remaining
