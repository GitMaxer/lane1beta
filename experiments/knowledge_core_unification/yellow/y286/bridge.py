"""Detached HKB factual generation gate for source-owned physical M."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from threading import RLock
import copy
import numpy as np
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.contract import encode
from ..y276.bank import canonical,digest
from ..y283.paged import PagedMemory

def qualified(memory,key):
    """Exact active joint source witness and recovered field, not evidence from prediction."""
    if type(memory) is not Memory or not memory.current() or not memory.content_current():raise ValueError('stale or corrupt HKB generation')
    f=factual(memory.owner,_probe(key));status,q=memory.recover(key)
    if status!='recovered' or f.evidence.status!='observed' or q is None or not f.paired.rows or f.conflict_mask:raise ValueError('source not qualified')
    slots=[s for page in memory.pages for s in page.slots if s.key==key]
    if len(slots)!=1 or slots[0].proof!=sha256(encode(f.evidence.pins)).hexdigest() or tuple((i,l) for i,l,_ in q.rows)!=tuple((i,l) for i,l,_ in f.paired.rows):raise ValueError('HKB slot witness or facet mismatch')
    np.testing.assert_allclose(values(q),values(f.paired),atol=1e-8,rtol=0.)
    # Full pins and factual content, independent of global generation; changing either invalidates observation.
    proof=digest(canonical(dict(address=key,pins=f.evidence.pins,field=f.paired.rows)))
    return proof,tuple(f.evidence.pins)

@dataclass(frozen=True,slots=True)
class GatewayPlan:
    generation:str
    role:str
    root:str
    inner:object

class Bridge:
    """One local single-writer detached gateway; no native authority.

    Physical receipt provenance is externally audited by the caller. The gate
    checks live HKB witness/content, not authenticity of arbitrary input arrays.
    """
    def __init__(self,memory,native_owner,theta,roles,capacity=32):
        if type(memory) is not Memory or not memory.current() or not memory.content_current():raise ValueError('HKB generation')
        if not isinstance(native_owner,str) or not native_owner or not roles or len(set(roles))!=len(roles):raise ValueError('owner roles')
        self._memory=memory;self._body=memory.owner;self._lock=RLock();self._roles={k:PagedMemory(native_owner,k,theta,capacity=capacity) for k in roles};self._entries={};self._issued={}
    def _current(self):
        if not self._memory.current() or not self._memory.content_current():raise ValueError('refresh required before dynamic read')
    @staticmethod
    def _source(key):return digest(canonical(key))
    def admit(self,role,key,revision,capture_proof,capture_pins,physical_pin,x,y,*,expected_root):
        with self._lock:
            self._current();epoch=self._memory.epoch
            if role not in self._roles or not isinstance(physical_pin,str) or not physical_pin:raise ValueError('role or physical witness')
            key=tuple(key);p,pins=qualified(self._memory,key)
            if p!=capture_proof or canonical(pins)!=canonical(capture_pins):raise ValueError('physical observation has stale source proof')
            source=self._source(key);receipt=digest(canonical([p,physical_pin,role]))
            if self._body._atlas.epoch!=epoch:raise ValueError('source changed')
            root=self._roles[role].replace(source,revision,receipt,x,y,expected_root=expected_root)
            self._entries[(role,source)]=dict(key=key,proof=p,receipt=receipt,revision=revision,active=True)
            self._issued.clear();return root
    def roots(self):return {k:v.root for k,v in self._roles.items()}
    def compile(self,role,ridge,*,nonexpansive=True):
        with self._lock:
            self._current();m=self._roles[role];p=m.compile(ridge,expected_root=m.root,nonexpansive=nonexpansive)
            q=GatewayPlan(self._memory.generation,role,m.root,p);self._issued[role]=q;return q
    def predict(self,x,plan):
        with self._lock:
            self._current()
            if type(plan) is not GatewayPlan or self._issued.get(plan.role) is not plan or plan.generation!=self._memory.generation:raise ValueError('stale gateway plan')
            return self._roles[plan.role].predict(x,plan.inner,expected_root=plan.root)
    @staticmethod
    def _fork(m):
        z=copy.copy(m);z._lock=RLock();z._slots=m._slots.copy();z._lineage=m._lineage.copy();z._pages=m._pages.copy();z._issued={}
        return z
    def refresh(self,memory):
        """Validate all tracked active source proofs; atomically publish changed role copies."""
        with self._lock:
            if type(memory) is not Memory or memory.owner is not self._body or (memory.width,memory.seed,memory.predicates)!=(self._memory.width,self._memory.seed,self._memory.predicates) or not memory.current() or not memory.content_current():raise ValueError('current same-owner and same-layout HKB required')
            if memory.epoch==self._memory.epoch and memory.generation==self._memory.generation:return dict(revoked=0,preserved=sum(e['active'] for e in self._entries.values()),roots=self.roots())
            epoch=memory.epoch;valid={};bad=[];preserved=0
            for (role,source),entry in self._entries.items():
                if not entry['active']:continue
                k=entry['key']
                if k not in valid:
                    try:valid[k]=qualified(memory,k)[0]
                    except (ValueError,AssertionError):valid[k]=None
                if valid[k]!=entry['proof']:bad.append((role,source,entry))
                else:preserved+=1
            if not memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('concurrent source update')
            staged=self._roles.copy();entries=self._entries.copy()
            for role,source,entry in bad:
                if staged[role] is self._roles[role]:staged[role]=self._fork(self._roles[role])
                m=staged[role];m.revoke(source,entry['revision'],entry['receipt'],expected_root=m.root)
                entries[(role,source)]={**entry,'active':False}
            if not memory.current() or self._body._atlas.epoch!=epoch:raise ValueError('concurrent source update')
            self._roles,self._entries,self._memory=staged,entries,memory;self._issued.clear()
            return dict(revoked=len(bad),preserved=preserved,roots=self.roots())
