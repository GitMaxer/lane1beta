"""Research-only data clone; reuses only recursively immutable native values."""
from __future__ import annotations

_PRIMITIVES=(int,float,bool,str)


def clone_data(value,memo,active):
    t=type(value)
    if value is None or t in _PRIMITIVES:return value
    ident=id(value)
    if ident in active:raise ValueError("Cyclic DHT owner data")
    if ident in memo:return memo[ident]
    active.add(ident)
    try:
        if t is tuple:
            if all(x is None or type(x) in _PRIMITIVES for x in value):
                result=value
            else:
                items=tuple(clone_data(x,memo,active) for x in value)
                result=value if all(a is b for a,b in zip(items,value,strict=True)) else items
        elif t is list:
            result=[clone_data(x,memo,active) for x in value]
        elif t is dict:
            result={clone_data(k,memo,active):clone_data(v,memo,active) for k,v in value.items()}
        elif t is set and all(type(x) is int for x in value):
            result=value.copy()
        else:
            raise ValueError("Require exact native data-only DHT clone")
        memo[ident]=result
        return result
    finally:
        active.remove(ident)


def clone_native_dht(dht):
    from ziwago.memory.hippocampus import SBCVSAShardedHippocampus
    if type(dht) is not SBCVSAShardedHippocampus:
        raise ValueError("Exact native DHT owner type required")
    result=object.__new__(type(dht))
    result.__dict__=clone_data(vars(dht),{},set())
    return result


def mutable_identities(value):
    """Independent structural ownership inventory for experimental audits."""
    seen=set();mutable=set()
    def visit(x):
        t=type(x)
        if x is None or t in _PRIMITIVES:return
        i=id(x)
        if i in seen:return
        seen.add(i)
        if t is tuple:
            for v in x:visit(v)
        elif t is list:
            mutable.add(i)
            for v in x:visit(v)
        elif t is dict:
            mutable.add(i)
            for k,v in x.items():visit(k);visit(v)
        elif t is set:
            mutable.add(i)
            if any(type(v) is not int for v in x):raise ValueError("Unexpected native set")
        else:raise ValueError("Unexpected native data")
    visit(value);return mutable
