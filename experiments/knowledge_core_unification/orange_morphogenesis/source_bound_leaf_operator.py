"""M422: current source-owned ordered leaf operator (detached, no execution).
A role's evidence set, generation and output are pinned. A source withdrawal
refits only its role atomically; old receipts cannot requalify and unrelated
roles remain bit-for-bit unchanged. External provenance is caller-supplied,
not authentication. This mechanism issues no native execution permission.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import json
from .ordered_leaf_operator import OrderedLeafOperator,_seq,Rule

def _hash(*x):return sha256(json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def _label(x):
    if type(x)is not str or not x:raise ValueError('explicit source identity')
    return x

def _hex(x):return type(x)is str and len(x)==64 and all(v in '0123456789abcdef'for v in x)

@dataclass(frozen=True)
class LeafObservation:
    source:str
    group:str
    provenance:str
    role:str
    split:str
    before:tuple[int,...]
    after:tuple[int,...]
    def __post_init__(self):
        for k in ('source','group','role'):_label(getattr(self,k))
        if not _hex(self.provenance)or self.split not in ('fit','cal','protected'):raise ValueError('source evidence pin and split')
        object.__setattr__(self,'before',_seq(self.before));object.__setattr__(self,'after',_seq(self.after))
    @property
    def pin(self):return _hash('leaf-observation-v1',self.source,self.group,self.provenance,self.role,self.split,self.before,self.after)

@dataclass(frozen=True)
class LeafOperatorReceipt:
    owner:str
    role:str
    generation:str
    input_pin:str
    rule:Rule
    output:tuple[int,...]
    payload_pin:str
    execution_permitted:bool=False

class SourceBoundLeafOperator:
    def __init__(self,rows):
        rows=tuple(rows)
        if not rows or any(type(r)is not LeafObservation for r in rows)or len({r.source for r in rows})!=len(rows):raise ValueError('immutable independent source observations')
        self._rows={r.source:r for r in rows};self._retired=set();self._lock=RLock();self._epochs={};self._roles={};self._generations={};self._owner=_hash('source-owner-v1',sorted((r.source,r.pin)for r in rows))
        for role in sorted({r.role for r in rows}):
            rr=[r for r in rows if r.role==role]
            # Exact local source witnesses and groups cannot manufacture
            # independent support under a renamed source ID.
            if len({r.group for r in rr})!=len(rr)or len({r.before for r in rr})!=len(rr)or len({(r.before,r.after)for r in rr})!=len(rr):raise ValueError('role source/content alias')
            self._epochs[role]=0;self._roles[role],self._generations[role]=self._prepare(role,frozenset(),0)
    def _prepare(self,role,retired,epoch):
        rows=[r for r in self._rows.values()if r.role==role and r.source not in retired]
        panels=[tuple((r.before,r.after)for r in rows if r.split==s)for s in ('fit','cal','protected')]
        model=OrderedLeafOperator(*panels)if all(panels)else None
        generation=_hash('role-generation-v1',self._owner,role,epoch,sorted((r.source,r.pin)for r in rows));return model,generation
    @property
    def owner(self):return self._owner
    def generation(self,role):
        with self._lock:return self._generations[role]
    def receipt(self,role,before,*,expected_owner,expected_generation):
        with self._lock:
            if expected_owner!=self._owner or self._generations.get(role)!=expected_generation:raise ValueError('current role owner/generation required')
            x=_seq(before);model=self._roles[role]
            if model is None:return None
            output=model.predict(x)
            if output is None:return None
            rule=model.select(x);ip=_hash(x);payload=_hash('leaf-output-v1',self._owner,role,expected_generation,ip,rule.remove,rule.append,rule.context,rule.length_kind,output)
            return LeafOperatorReceipt(self._owner,role,expected_generation,ip,rule,output,payload)
    def verify(self,receipt,before,*,expected_owner):
        if type(receipt)is not LeafOperatorReceipt or receipt.execution_permitted is not False:return False
        with self._lock:
            try:r=self.receipt(receipt.role,before,expected_owner=expected_owner,expected_generation=receipt.generation)
            except (KeyError,ValueError):return False
            return r==receipt
    def withdraw(self,source,*,expected_owner,expected_source_pin,expected_generation):
        with self._lock:
            row=self._rows.get(source)
            if expected_owner!=self._owner or row is None or source in self._retired or row.pin!=expected_source_pin or self._generations[row.role]!=expected_generation:raise ValueError('current exact source and role generation required')
            retired=self._retired|{source};epoch=self._epochs[row.role]+1
            model,generation=self._prepare(row.role,retired,epoch)
            # No partial publish if reconstruction fails.
            self._retired=retired;self._epochs[row.role]=epoch;self._roles[row.role]=model;self._generations[row.role]=generation
            return generation
