"""Exact bounded bitemporal metadata interval+acquisition bitset index.
Only compiles actual immutable caller-declared ledger. Does not determine
truth, retrieve absent episodes, or bypass native DHT content attestation.
"""
from __future__ import annotations
from bisect import bisect_right
from dataclasses import dataclass
from types import MappingProxyType

from .cam_context import FactKey,VersionLedger,VersionResult,_real

_MAX=512


@dataclass(frozen=True)
class _Plan:
    records:tuple
    acquired:tuple
    boundaries:tuple
    masks:tuple
    ancestors:tuple


def _build(rows):
    index={r.record_id:i for i,r in enumerate(rows)}
    ancestors=[];events={}
    for i,r in enumerate(rows):
        bits=0
        for parent in r.supersedes:
            j=index[parent]
            if j>=i:raise ValueError("Noncausal compiled version ancestry")
            bits|=(1<<j)|ancestors[j]
        ancestors.append(bits)
        starts,ends=events.get(r.valid_from,(0,0));events[r.valid_from]=(starts|(1<<i),ends)
        if r.valid_until is not None:
            starts,ends=events.get(r.valid_until,(0,0));events[r.valid_until]=(starts,ends|(1<<i))
    boundaries=tuple(sorted(events));mask=0;masks=[]
    for t in boundaries:
        starts,ends=events[t];mask=(mask&~ends)|starts;masks.append(mask)
    return _Plan(tuple(rows),tuple(r.acquired_at for r in rows),boundaries,tuple(masks),tuple(ancestors))


def _bits(mask):
    while mask:
        lsb=mask&-mask;yield lsb.bit_length()-1;mask^=lsb


@dataclass(frozen=True,init=False,eq=False)
class CompiledVersionLedger:
    ledger:VersionLedger
    plans:object
    def __init__(self,ledger):
        if type(ledger) is not VersionLedger or len(ledger.records)>_MAX:
            raise ValueError("Bounded exact immutable version ledger required")
        p={}
        for r in ledger.records:p.setdefault(r.key,[]).append(r)
        object.__setattr__(self,"ledger",ledger)
        object.__setattr__(self,"plans",MappingProxyType({k:_build(v) for k,v in p.items()}))

    def query(self,key,*,valid_at,known_at):
        if not isinstance(key,FactKey):raise ValueError("key must be FactKey")
        v_at,k_at=_real(valid_at,"valid_at"),_real(known_at,"known_at")
        plan=self.plans.get(key)
        if plan is None:return VersionResult("unknown",None,(),reason="no_acquired_evidence")
        count=bisect_right(plan.acquired,k_at)
        if not count:return VersionResult("unknown",None,(),reason="no_acquired_evidence")
        j=bisect_right(plan.boundaries,v_at)-1
        mask=plan.masks[j]&((1<<count)-1) if j>=0 else 0
        if not mask:return VersionResult("unknown",None,(),reason="no_applicable_validity")
        suppressed=0
        for i in _bits(mask):suppressed|=plan.ancestors[i]
        active=[plan.records[i] for i in _bits(mask&~suppressed)]
        ids=tuple(sorted(r.record_id for r in active))
        values=tuple(sorted({r.value for r in active if r.value is not None}))
        unknown=any(r.value is None for r in active)
        if not values:return VersionResult("unknown",None,ids,reason="explicit_unknown")
        if len(values)!=1 or unknown:
            return VersionResult("conflict",None,ids,values,"unknown_conflicts_with_assertion" if unknown else "contradictory_assertions")
        return VersionResult("known",values[0],ids)
