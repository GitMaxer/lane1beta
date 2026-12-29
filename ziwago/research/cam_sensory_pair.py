"""Experimental two actual read observations; explicit group boundaries.

No assumption that two ticks are independent. Identical/repeated/correlated
observations are controls, not extra evidence by fiat. A single or failed
group is discarded; no source is admitted before the second physical tick.
"""
from __future__ import annotations
from contextlib import contextmanager
import math

PAIR_MODES=("pair_observe","pair_admit","pair_energy_observe","pair_energy_admit")
PAIR_KINDS=("first_only","second_only","mean","consensus")


@contextmanager
def sensory_pair_group(owner):
    """The caller declares only the observation boundary, never the source."""
    from .cam_sensory_anchor import _SCOPE
    s=_SCOPE.get()
    if s is None or s["owner"] is not owner or s["mode"]!="read" or s["policy"].mode not in PAIR_MODES or s.get("pair_group") is not None:
        raise RuntimeError("Explicit nonnested two-view group required")
    g=dict(start_tick=int(owner.tick_n),count=0,limit=2,first=None,invalid=False)
    s["pair_group"]=g
    try:yield
    finally:
        # Even a failed or incomplete group cannot become a later pair.
        s["pair_group"]=None


def preflight(s,owner):
    g=s.get("pair_group")
    if g is None or g["invalid"] or g["count"]>=g["limit"] or int(owner.tick_n)!=g["start_tick"]+g["count"]:
        raise RuntimeError("Invalid or exhausted physical pair group")


def invalidate(s):
    if s.get("pair_group") is not None:
        s["pair_group"]["invalid"]=True;s["pair_group"]["first"]=None
        if "views" in s["pair_group"]:s["pair_group"]["views"]=[]


def aggregate_ranks(a,b):
    if len(a)<4 or len(a)!=len(b):return []
    first=dict(a);second=dict(b)
    if len(first)!=len(a) or len(second)!=len(b) or set(first)!=set(second):return []
    if any(not math.isfinite(x) or not -1<=x<=1 for x in (*first.values(),*second.values())):
        raise ValueError("Invalid pair raw scores")
    return sorted(((eid,.5*math.fsum((first[eid],second[eid]))) for eid in first),key=lambda p:(-p[1],p[0]))


def pair_snapshot(s,owner,raw_input):
    from .cam_sensory_anchor import _cos
    from ziwago.organism.trainer_handoff import data_sha256
    index=s["geometry_index"];ranks,g=index.scan(owner,raw_input)
    rad=index.radial(ranks,g)
    group=s["pair_group"]
    if group["invalid"] or int(owner.tick_n)!=group["start_tick"]+group["count"]+1:
        raise RuntimeError("Pair physical tick ordering differs")
    group["count"]+=1
    current=dict(ranks=ranks,geometry=g,radial=rad,
                 input_sha256=data_sha256(raw_input.detach().flatten()),tick=int(owner.tick_n))
    if group["count"]==1:
        group["first"]=(current,raw_input.detach().clone())
        return current,None
    first,q1=group["first"];group["first"]=None
    pooled=aggregate_ranks(first["ranks"],ranks)
    pg=index.metrics_for_rank(pooled);pr=index.radial(pooled,pg)
    agreement=_cos(q1,raw_input)
    top=pooled[0][0] if pooled else None
    d1=dict(first["ranks"]);d2=dict(ranks)
    same_top=bool(pooled and first["ranks"][0][0]==ranks[0][0]==top)
    pair=dict(first_sha256=first["input_sha256"],first_tick=first["tick"],
              first=first,second=current,pooled_ranks=pooled,pooled_geometry=pg,pooled_radial=pr,
              agreement=agreement,min_view_score=min(d1[top],d2[top]) if top is not None else None,
              same_top=same_top,valid=bool(first["geometry"]["valid"] and g["valid"] and pg["valid"]))
    if s.get("energy_index") is not None:
        pair["energy"]=s["energy_index"].observe(q1,raw_input,pair)
    return current,pair


def choose_pair(pair,policy):
    from .cam_sensory_radial import radial_choose
    if pair is None:return None
    if policy.pair_kind in ("first_only","second_only"):
        r=pair["first" if policy.pair_kind=="first_only" else "second"]
        # Baselines still cannot act without the explicit physical second
        # view and intact common owner. Do not select stale first evidence.
        if not pair["second"]["geometry"]["valid"] or not r["geometry"]["valid"]:return None
        return radial_choose(r["ranks"],r["geometry"],r["radial"],policy)
    if not pair["valid"] or pair["agreement"]<policy.pair_agreement or pair["min_view_score"]<policy.pair_view_floor:
        return None
    if policy.pair_kind=="consensus" and not pair["same_top"]:return None
    return radial_choose(pair["pooled_ranks"],pair["pooled_geometry"],pair["pooled_radial"],policy)
