"""Research-only identity aggregation of actual current native episode anchors."""
from __future__ import annotations
import math
def rank_identities(queries,catalog,mode):
    # queries: phase -> {native episode ID: score}; catalog maps original
    # native write receipts to identity and phase, not inferred IDs.
    if mode not in ("middle","aligned_mean","any_mean","aligned_min") or set(queries)!={0,1,2}:raise ValueError("invalid anchor geometry")
    inv={}
    for ep,(source,phase) in catalog.items():
        if type(ep) is not int or phase not in (0,1,2) or phase in inv.setdefault(source,{}):raise ValueError("duplicate or invalid native anchor")
        inv[source][phase]=ep
    if not inv or any(set(x)!={0,1,2} for x in inv.values()):raise ValueError("incomplete anchor identities")
    if any(ep not in catalog or not math.isfinite(s) or s<0 for v in queries.values() for ep,s in v.items()):raise ValueError("invalid actual score")
    by={}
    for source,ep in inv.items():
        aligned=[queries[i].get(ep[i],0.) for i in range(3)]
        if mode=="middle":score=aligned[1]
        elif mode=="aligned_mean":score=sum(aligned)/3
        elif mode=="aligned_min":score=min(aligned)
        else:score=sum(max(queries[i].get(j,0.) for j in ep.values()) for i in range(3))/3
        by[source]=score
    return sorted(by.items(),key=lambda z:(-z[1],z[0]))
def select(rank,floor=.4,gap=.1):
    if not rank or rank[0][1]<floor or rank[0][1]-(rank[1][1] if len(rank)>1 else 0.)<gap:return None
    return rank[0][0]
