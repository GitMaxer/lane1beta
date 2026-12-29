"""Experimental batched C JSON emission of the unchanged typed v2 byte stream.

Input node budget bounds each encoded group, not bytes of one scalar
string or sorted integer set. No mutable object memo, no skipped owner
data, no permission to reuse a previous hash across a closure boundary.
"""
from __future__ import annotations
from .cam_dht_stream_fingerprint import _NodeBudget,_encode

_SCALARS=(int,float,bool,str)

def _limited(value,budget):
    budget[0]-=1
    if budget[0]<0:raise _NodeBudget
    t=type(value)
    if value is None or t in _SCALARS:return value
    if t in (tuple,list):
        n=len(value)
        if n>budget[0]:raise _NodeBudget
        # Native SBC codes and posting IDs are dense primitive sequences.
        # Avoid recursively boxing identical scalar nodes; preserve exact
        # type tags, ordering and JSON validation.
        if all(x is None or type(x) in _SCALARS for x in value):
            budget[0]-=n;children=value if t is tuple else tuple(value)
        else:children=tuple(_limited(x,budget) for x in value)
        return ("tuple" if t is tuple else "list",children)
    if t is dict:
        if 2*len(value)>budget[0]:raise _NodeBudget
        return ("dict",tuple((_limited(k,budget),_limited(v,budget)) for k,v in value.items()))
    if t is set:
        if len(value)>budget[0]:raise _NodeBudget
        if not all(type(x) is int for x in value):raise ValueError("Unexpected native DHT set")
        budget[0]-=len(value);return ("set",tuple(sorted(value)))
    raise ValueError("Unexpected native DHT owner data")

def _converted(value,budget,is_pair):
    if is_pair:
        k,v=value
        return (_limited(k,budget),_limited(v,budget))
    return _limited(value,budget)

def _groups(values,limit,is_pair):
    """Emit comma-delimited items in bounded groups, no enclosing brackets."""
    group=[];remaining=limit;emitted=False
    for value in values:
        budget=[remaining]
        try:tree=_converted(value,budget,is_pair)
        except _NodeBudget:
            if group:
                if emitted:yield b','
                yield _encode(group)[1:-1]
                emitted=True;group=[];remaining=limit
            budget=[limit]
            try:tree=_converted(value,budget,is_pair)
            except _NodeBudget:
                if emitted:yield b','
                if is_pair:
                    k,v=value
                    yield b'[';yield from _emit(k,limit);yield b','
                    yield from _emit(v,limit);yield b']'
                else:yield from _emit(value,limit)
                emitted=True;continue
        group.append(tree);remaining=budget[0]
    if group:
        if emitted:yield b','
        yield _encode(group)[1:-1]

def _emit(value,limit):
    try:
        tree=_limited(value,[limit])
    except _NodeBudget:pass
    else:
        yield _encode(tree);return
    t=type(value)
    if t is dict:
        yield b'["dict",[';yield from _groups(value.items(),limit,True);yield b']]'
    elif t in (tuple,list):
        yield b'["tuple",[' if t is tuple else b'["list",['
        yield from _groups(value,limit,False);yield b']]'
    elif t is set:
        if not all(type(x) is int for x in value):raise ValueError("Unexpected native DHT set")
        ordered=sorted(value);yield b'["set",['
        for i in range(0,len(ordered),limit):
            if i:yield b','
            yield _encode(ordered[i:i+limit])[1:-1]
        yield b']]'
    else:raise RuntimeError("Scalar exceeded node budget")

def iter_grouped_owner_chunks(dht,*,max_nodes=8192):
    if type(max_nodes) is not int or not 64<=max_nodes<=65536:
        raise ValueError("Bounded streaming fingerprint node budget")
    yield from _emit(vars(dht),max_nodes)
