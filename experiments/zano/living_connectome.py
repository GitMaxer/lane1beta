"""Reference structural plasticity; immutable proposals, no Flat integration."""
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class Edge:
    pre: int
    post: int
    utility: float
    protected: bool = False


def propose(edges, candidates, n, max_swaps=1, margin=0.0):
    """Replace weak unprotected edges with better candidates; preserve fan-in."""
    if type(n) is not int or n < 1 or type(max_swaps) is not int or max_swaps < 0 or not math.isfinite(margin) or margin < 0:
        raise ValueError('invalid configuration')
    edges, candidates = tuple(edges), tuple(candidates)
    for group in (edges, candidates):
        keys=set()
        for e in group:
            k=(e.pre,e.post)
            if type(e.pre) is not int or type(e.post) is not int or not (0<=e.pre<n and 0<=e.post<n) or e.pre==e.post or k in keys or not math.isfinite(e.utility):
                raise ValueError('invalid edge')
            keys.add(k)
    result=list(edges)
    occupied={(e.pre,e.post) for e in edges}
    for c in sorted(candidates,key=lambda e:(-e.utility,e.pre,e.post)):
        if max_swaps==0: break
        if (c.pre,c.post) in occupied or c.protected: continue
        eligible=[i for i,e in enumerate(result) if e.post==c.post and not e.protected and e in edges]
        if not eligible: continue
        i=min(eligible,key=lambda i:(result[i].utility,result[i].pre))
        if c.utility-result[i].utility <= margin: continue
        result[i]=c
        occupied.add((c.pre,c.post))
        max_swaps-=1
    return tuple(result)


def eligibility(previous, pre, post_error, dt, tau):
    """Exact held-input eligibility filter; third factor applied separately."""
    if not all(map(math.isfinite,(previous,pre,post_error,dt,tau))) or dt<0 or tau<=0:
        raise ValueError('invalid trace')
    target=pre*post_error
    if not math.isfinite(target): raise ValueError('overflow')
    a=-math.expm1(-dt/tau)
    return (1-a)*previous+a*target
