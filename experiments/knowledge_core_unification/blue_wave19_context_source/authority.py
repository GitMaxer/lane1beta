"""Experimental issued-object authenticity for immutable source geometry.

An arbitrary dataclass with a copied source pin is not a qualified frame.
Bind object identity and exact digest at issuance; stale/replaced/tampered
values refuse. Scope is process-local, not a persisted signature or factual
owner. Future serialization must revalidate exact observations.
"""
import weakref
from ..blue_wave18_ca3_source_gate.gate import require
_ISSUED={}
def issue(x):
    i=id(x);_ISSUED[i]=(weakref.ref(x,lambda _,i=i:_ISSUED.pop(i,None)),x.digest());return x
def issued(x):
    r=_ISSUED.get(id(x));return r is not None and r[0]() is x and r[1]==x.digest()
def current(x,source,pin):
    return issued(x) and source.model.current(source.owner) and source.model.source_pin==pin
def assert_issued(x):require(issued(x),'unissued or tampered geometry')
