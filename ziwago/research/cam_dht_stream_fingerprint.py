"""Bounded-subtree streaming of the exact CXXVI canonical JSON byte stream."""
from __future__ import annotations
import json

class _NodeBudget(Exception):
    pass


def _limited(value,budget):
    budget[0]-=1
    if budget[0]<0:raise _NodeBudget
    t=type(value)
    if value is None or t in (int,float,bool,str):return value
    if t is tuple:return ("tuple",tuple(_limited(x,budget) for x in value))
    if t is list:return ("list",tuple(_limited(x,budget) for x in value))
    if t is dict:return ("dict",tuple((_limited(k,budget),_limited(v,budget)) for k,v in value.items()))
    if t is set and all(type(x) is int for x in value):
        budget[0]-=len(value)
        if budget[0]<0:raise _NodeBudget
        return ("set",tuple(sorted(value)))
    raise ValueError("Unexpected native DHT owner data")


def _encode(tree):
    return json.dumps(tree,ensure_ascii=False,allow_nan=False,
        separators=(",",":")).encode("utf-8","strict")


def _try(value,limit):
    try:return _encode(_limited(value,[limit]))
    except _NodeBudget:return None


def _pair(key,value,limit):
    budget=[limit]
    try:return _encode((_limited(key,budget),_limited(value,budget)))
    except _NodeBudget:return None


def _emit(value,limit):
    small=_try(value,limit)
    if small is not None:
        yield small;return
    t=type(value)
    if t is dict:
        yield b'["dict",['
        for i,(k,v) in enumerate(value.items()):
            if i:yield b','
            pair=_pair(k,v,limit)
            if pair is not None:yield pair
            else:
                yield b'[';yield from _emit(k,limit);yield b','
                yield from _emit(v,limit);yield b']'
        yield b']]'
    elif t in (tuple,list):
        yield b'["tuple",[' if t is tuple else b'["list",['
        for i,x in enumerate(value):
            if i:yield b','
            yield from _emit(x,limit)
        yield b']]'
    elif t is set:
        if not all(type(x) is int for x in value):raise ValueError("Unexpected native DHT set")
        yield b'["set",['
        ordered=sorted(value)
        for i in range(0,len(ordered),limit):
            if i:yield b','
            yield _encode(ordered[i:i+limit])[1:-1]
        yield b']]'
    else:
        raise RuntimeError("Scalar exceeded node budget")


def iter_canonical_owner_chunks(dht,*,max_nodes=8192):
    """Same bytes as canonical_owner_bytes, bounded input subtree nodes.

    Node (not byte) cap; one scalar string and sorted native integer set may
    still require their own finite memory. No arbitrary writer/callback scope.
    """
    if type(max_nodes) is not int or not 64<=max_nodes<=65536:
        raise ValueError("Bounded streaming fingerprint node budget")
    yield from _emit(vars(dht),max_nodes)
