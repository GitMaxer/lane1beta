"""Witness-verified candidate transport recovery; no write/execution authority."""
from dataclasses import dataclass
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory,AffineBlock,_valid_key
from experiments.knowledge_core_unification.hkb.contract import require
from experiments.knowledge_core_unification.hkb.superposition import Slot,TOL,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y238.affine import AffinePlan
from ..y240.erasure_update import recover
from ..y242.interleave import Interleaver

@dataclass(frozen=True)
class Receipt:
    rows:tuple
    method:str
    memory_generation:str
    execution_permitted:bool=False


def verify(memory,block,plan,transport,keys,*,interleaver=None):
    require(type(memory) is AffineMemory and type(block) is AffineBlock and type(plan) is AffinePlan and type(keys) is tuple and len(keys)<=256,'bounded explicit transport read')
    def refused(status):return Receipt(((status,None),)*len(keys),status,memory.generation)
    if not memory.current():return refused('stale')
    if not memory.content_current() or not any(p is block for p in memory.blocks):return refused('interference')
    if interleaver is not None:
        if type(interleaver) is not Interleaver or interleaver!=Interleaver.compile(memory.owner._owner.namespace,memory.seed,block):return refused('transport_layout')
        logical=interleaver.decode(transport)
    else:logical=transport
    candidate=recover(memory,block,plan,logical)
    if not memory.current():return refused('stale')
    if candidate.rows is None:return Receipt(tuple(('interference',None) if _valid_key(k) and any(s.key==k for s in block.slots) else ('missing',None) for k in keys),candidate.method,memory.generation)
    slots={s.key:s for s in block.slots};verified={}
    for key in keys:
        if not _valid_key(key) or key not in slots or key in verified:continue
        f=factual(memory.owner,_probe(key));slot=slots[key]
        if not memory.current():return refused('stale')
        if Slot.from_facts(key,f)!=slot or np.max(abs(values(candidate.rows[key])-values(f.paired)))>TOL:
            verified[key]=('interference',None)
        else:verified[key]=('witness_verified',candidate.rows[key])
    if not memory.current():return refused('stale')
    return Receipt(tuple(verified.get(k,('missing',None)) if _valid_key(k) else ('missing',None) for k in keys),candidate.method,memory.generation)
