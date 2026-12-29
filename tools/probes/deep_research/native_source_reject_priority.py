"""Research V664: pre-transition only prompt priority, no admission policy."""
from __future__ import annotations

import math


def source_priority(order, keys, content, role, *, eos, policy):
    order=tuple(order)
    keys=tuple(keys)
    content=tuple(content)
    role=tuple(role)
    if not order or len(set(order))!=len(order) or len(set(keys))!=len(keys) or len(keys)!=len(content) or len(keys)!=len(role):
        raise ValueError("invalid priority inventory")
    if type(eos) is not int or any(type(p) is not str or not p for p in order):
        raise ValueError("invalid source order/EOS identity")
    if policy not in ("weakest","coverage"):
        raise ValueError("unknown source priority policy")
    margins={p:[] for p in order}
    for k,c,r in zip(keys,content,role,strict=True):
        if len(k)!=3 or k[0] not in margins or type(k[1]) is not int or type(k[2]) is not int:
            raise ValueError("foreign source key")
        if not math.isfinite(c) or not math.isfinite(r):
            raise ValueError("nonfinite prior margin")
        if r>0 and (k[2]==eos or c>0):
            margins[k[0]].append(r if k[2]==eos else min(c,r))
    index={p:i for i,p in enumerate(order)}
    def key(p):
        values=margins[p]
        if not values:return (1,0.,0.,index[p])
        if policy=="weakest":return (0,min(values),0.,index[p])
        return (0,-len(values),min(values),index[p])
    return tuple(sorted(order,key=key))


def witness_cost(order, ticks, lost_prompts, *, protected_count):
    """Fixed-record counterfactual only; no native capture or acceptance shortcut."""
    order=tuple(order)
    lost=set(lost_prompts)
    if not order or len(set(order))!=len(order) or set(order)!=set(ticks) or not lost<=set(order):
        raise ValueError("incomplete/foreign source inventory")
    if any(type(n) is not int or n<0 for n in ticks.values()):
        raise ValueError("invalid recorded source cost")
    if type(protected_count) is not int or protected_count<0 or (lost and protected_count<len(lost)):
        raise ValueError("invalid protected source count")
    spent=0
    for i,p in enumerate(order):
        spent+=ticks[p]
        if p in lost:
            return dict(admitted=False,prompt=p,observed=i+1,censored=len(order)-i-1,capture_ticks=spent)
    return dict(admitted=protected_count>0,prompt=None,observed=len(order),censored=0,capture_ticks=spent)
