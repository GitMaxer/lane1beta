"""Experimental routing policy; normalized modulators, not concentrations."""
import math

def select(distances, current, capacity, ach, ne, energy, learn=False):
    """Pure proposal: None means abstain; len(distances) means recruit."""
    d=tuple(distances)
    if type(capacity) is not int or capacity<1 or len(d)>capacity:
        raise ValueError("capacity")
    if current is not None and (type(current) is not int or not 0<=current<len(d)):
        raise ValueError("current")
    if any(not math.isfinite(x) or not 0<=x<=1 for x in (ach,ne,energy)):
        raise ValueError("modulators")
    if any(not math.isfinite(x) or not 0<=x<=2 for x in d):
        raise ValueError("distances")
    radius=.5-.3*ach
    candidates=[i for i,x in enumerate(d) if x<=radius]
    if candidates:
        return min(candidates,key=lambda i:(d[i]-(.15*(1-ne) if i==current else 0),i))
    if learn and energy>=.3 and len(d)<capacity:
        return len(d)
    return None

def plasticity(da,energy,base=.1):
    if any(not math.isfinite(x) or not 0<=x<=1 for x in (da,energy,base)):
        raise ValueError("plasticity")
    return base*da*energy
