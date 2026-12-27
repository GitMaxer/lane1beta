"""Equal-volume graph chemistry reference; time in ms, inverse-ms rates.

Canonical symmetric pair splitting is second-order for overlapping edges,
exact for disjoint pairs, positive and mass-conserving up to rounding. It is
not an exact global graph solver. The explicit substeps parameter controls
the splitting error without silently changing the physical interval.
"""
import math

def canonical_groups(n,edges):
    seen=set(); canonical=[]
    for i,j,rate in edges:
        if type(i) is not int or type(j) is not int or not (0<=i<n and 0<=j<n) or i==j:
            raise ValueError("invalid edge")
        i,j=sorted((i,j))
        if (i,j) in seen or not math.isfinite(rate) or rate<0:
            raise ValueError("duplicate edge or invalid rate")
        seen.add((i,j)); canonical.append((i,j,float(rate)))
    # Deterministic greedy edge coloring: any disjoint edges commute,
    # including nonconsecutive edges in the canonical list. A chain now
    # requires two groups instead of one group per edge.
    groups=[]; occupied=[]
    for i,j,r in sorted(canonical):
        for g,used in zip(groups,occupied):
            if i not in used and j not in used:
                g.append((i,j,r)); used.update((i,j));break
        else:
            groups.append([(i,j,r)]);occupied.append({i,j})
    return tuple(tuple(g) for g in groups)

def _schedule(groups):
    # Disjoint edges in each group commute. The middle two half steps fuse.
    if not groups: return ()
    return tuple((g,.5) for g in groups[:-1])+((groups[-1],1.),)+tuple((g,.5) for g in reversed(groups[:-1]))

def diffuse(field,edges,dt,*,substeps=1):
    x=[float(v) for v in field]; dt=float(dt)
    if not math.isfinite(dt) or dt<0 or any(not math.isfinite(v) or v<0 for v in x) or type(substeps) is not int or substeps<1:
        raise ValueError("invalid field, time or substeps")
    schedule=_schedule(canonical_groups(len(x),edges))
    return _diffuse_validated(x,schedule,dt,substeps)

def _diffuse_validated(x,schedule,dt,substeps=1):
    """Apply a prevalidated static schedule to a disposable field."""
    if dt==0: return x
    for _ in range(substeps):
        for group,f in schedule:
            h=(dt/substeps)*f
            for i,j,r in group:
                # rate*time before the factor two avoids inf*0 at tiny h.
                a=-.5*math.expm1(-2*(r*h)) if r and h else 0.
                u,v=x[i],x[j]
                x[i],x[j]=(1-a)*u+a*v,a*u+(1-a)*v
    if not all(math.isfinite(v) and v>=0 for v in x):
        raise ValueError("diffusion overflow")
    return x

def occupancy(bound, concentration, kon, koff, dt):
    """Exact held-concentration reversible binding; fraction in [0,1]."""
    if not all(math.isfinite(v) and v >= 0 for v in (bound, concentration, kon, koff, dt)) or bound > 1:
        raise ValueError('invalid receptor parameters')
    on = kon * concentration
    total = on + koff
    if not math.isfinite(total):
        raise ValueError('rate overflow')
    if total == 0 or dt == 0:
        return bound
    alpha = -math.expm1(-total * dt)
    return (1-alpha)*bound + alpha*(on/total)
