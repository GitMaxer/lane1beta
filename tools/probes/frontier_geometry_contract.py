"""Finite read-only geometry metrics; no teacher, model, or runtime changes.

Distances are descriptive. A missing physical event is unavailable, not
an observed zero vector. Comparisons are paired and retain support counts.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from collections import Counter
from statistics import median
import math

MAX_DIM=65536
MAX_STEPS=64


def _finite(x):return type(x) in (float,int) and math.isfinite(x)


def _vector(v):
    if not isinstance(v,tuple) or not 1<=len(v)<=MAX_DIM or any(not _finite(x) for x in v):
        raise ValueError('invalid finite vector')
    return v


@dataclass(frozen=True)
class Distance:
    available:bool
    exact:bool|None
    l2:float|None
    relative_l2:float|None
    cosine_distance:float|None
    norm_a:float|None
    norm_b:float|None
    reason:str|None=None


def distance(a,b):
    if a is None or b is None:
        return Distance(False,None,None,None,None,None,None,'missing_observation')
    a,b=_vector(a),_vector(b)
    if len(a)!=len(b):raise ValueError('unaligned vector lengths')
    na,nb=math.hypot(*a),math.hypot(*b)
    d=math.hypot(*(x-y for x,y in zip(a,b)))
    if not all(map(math.isfinite,(na,nb,d))):raise ValueError('unrepresentable geometry')
    rel=float(2*(d/max(na,nb))/(na/max(na,nb)+nb/max(na,nb))) if max(na,nb)>0 else None
    cos=None if min(na,nb)==0 else min(2.,max(0.,1-math.fsum((x/na)*(y/nb) for x,y in zip(a,b))))
    return Distance(True,a==b,d,rel,cos,na,nb,'zero_direction' if min(na,nb)==0 else None)


def token_relation(a,b):
    if any(not isinstance(v,tuple) or not v or any(type(x) is not int or x<0 for x in v) for v in (a,b)):
        raise ValueError('invalid BPE sequence')
    ca,cb=Counter(a),Counter(b)
    return dict(length_a=len(a),length_b=len(b),same_sequence=a==b,same_bag=ca==cb,
                bag_jaccard=sum((ca&cb).values())/sum((ca|cb).values()))


def route_dtw(a,b):
    """Clock-visible route vectors only; no trajectory or semantic equivalence claim."""
    if a is None or b is None:return dict(available=False,reason='missing_route',cost=None,path_steps=None)
    if (not isinstance(a,tuple) or not isinstance(b,tuple) or not 1<=len(a)<=MAX_STEPS
            or not 1<=len(b)<=MAX_STEPS):raise ValueError('invalid bounded route')
    rows=tuple(_vector(v) for v in a+b)
    if len({len(v) for v in rows})!=1:raise ValueError('unaligned trajectory dimensions')
    if any(any(x<0 for x in v) or abs(math.fsum(v)-1)>1e-4 for v in rows):
        raise ValueError('route weights must be nonnegative and sum to one')
    dp={(0,0):(0.,0)}
    for i,x in enumerate(a,1):
        for j,y in enumerate(b,1):
            prev=min((dp.get(p,(math.inf,0)) for p in ((i-1,j-1),(i-1,j),(i,j-1))))
            cost=.5*math.fsum(abs(m-n) for m,n in zip(x,y))
            dp[i,j]=(prev[0]+cost,prev[1]+1)
    value,n=dp[len(a),len(b)]
    return dict(available=True,reason=None,cost=value/n,path_steps=n,steps_a=len(a),steps_b=len(b))


def summarize_distances(pairs, stages):
    """Report denominators, both-zero cases and missing measurements explicitly."""
    result={}
    for stage in stages:
        levels={}
        for kind in ('same','different'):
            vals=[p['layers'][stage] for p in pairs if p['kind']==kind]
            usable=[x['relative_l2'] for x in vals if x['available'] and x['relative_l2'] is not None]
            levels[kind]=dict(total=len(vals),observed=sum(x['available'] for x in vals),
              directional=len(usable),missing=sum(not x['available'] for x in vals),
              exact=sum(x['exact'] is True for x in vals),median_relative_l2=median(usable) if usable else None)
        result[stage]=levels
    return result


def ordering(same: Distance,different: Distance):
    """Positive: paraphrase closer than opposing meaning, within a matched triplet."""
    if not same.available or not different.available or same.relative_l2 is None or different.relative_l2 is None:
        return dict(available=False,margin=None,ordered=None)
    delta=different.relative_l2-same.relative_l2
    return dict(available=True,margin=delta,ordered=delta>0)


def opposing_margin_bound(a,b,wa,wb):
    """Necessary pair bound for this observed linear readout, not future capacity."""
    if a is None or b is None:return dict(available=False,reason='missing_physical_decoder_event')
    a,b,wa,wb=map(_vector,(a,b,wa,wb))
    if len({len(x) for x in (a,b,wa,wb)})!=1:raise ValueError('different decoder geometry')
    w=tuple(x-y for x,y in zip(wa,wb))
    ma=math.fsum(x*y for x,y in zip(a,w));mb=-math.fsum(x*y for x,y in zip(b,w))
    cap=max(math.hypot(*wa),math.hypot(*wb))
    geom=math.hypot(*(x-y for x,y in zip(a,b)))
    half=(ma+mb)/2
    ceiling=cap*geom
    if not all(map(math.isfinite,(ma,mb,half,ceiling))):raise ValueError('nonfinite margin bound')
    if min(ma,mb)>half+1e-10*max(1.,abs(half)) or half>ceiling+1e-10*max(1.,abs(ceiling)):
        raise ValueError('pair bound arithmetic mismatch')
    return dict(available=True,reason=None,margin_a=ma,margin_b=mb,minimum=min(ma,mb),
                half_pair_sum=half,observed_column_norm_cap=cap,necessary_ceiling=ceiling)
