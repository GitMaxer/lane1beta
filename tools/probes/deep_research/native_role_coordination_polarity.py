"""Research V651: learn which of two coordinated observed roles is live.

First/second labels describe the input-side scope contrast, never target
answer tokens. Exact learned connector context, no token-ID lookup table
or filler identities. Conflicting operators/multiple candidates decline.
"""
from __future__ import annotations
from dataclasses import dataclass
from .native_role_coordination import fit_coordination,locate_coordination,CoordinationMap

@dataclass(frozen=True)
class CoordinationPolarity:
    first_live:CoordinationMap
    second_live:CoordinationMap

def fit_coordination_polarity(ambiguous,first_live,second_live):
    first=fit_coordination(ambiguous,first_live)
    second=fit_coordination(ambiguous,second_live)
    if set(first.exclusion)&set(second.exclusion):raise ValueError("conflicting learned role polarity")
    return CoordinationPolarity(first,second)

def locate_coordination_polarity(vectors,model,guard):
    if type(model) is not CoordinationPolarity:raise ValueError("invalid coordination polarity model")
    a=locate_coordination(vectors,model.first_live,guard)
    b=locate_coordination(vectors,model.second_live,guard)
    ambiguous=set(a["ambiguous_pairs"]+b["ambiguous_pairs"])
    x=set(a["exclusion_pairs"]);y=set(b["exclusion_pairs"])
    receipt=dict(ambiguous_pairs=sorted(ambiguous),first_live_pairs=sorted(x),second_live_pairs=sorted(y))
    if ambiguous and not (x or y):return None,dict(receipt,status="ambiguous")
    if len(x)==1 and not (ambiguous or y):
        p=next(iter(x))[0];return p,dict(receipt,status="first_live",position=p)
    if len(y)==1 and not (ambiguous or x):
        p=next(iter(y))[1];return p,dict(receipt,status="second_live",position=p)
    if ambiguous or x or y:return None,dict(receipt,status="conflicting")
    return None,dict(receipt,status="unresolved")
