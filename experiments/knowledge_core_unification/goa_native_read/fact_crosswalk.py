"""Explicit bridge to the actual sole HKB source owner used by NKB5/Y427.

This never acquires or copies a page. An existing locally acquired NKB3
lease alone is not factual authority. The *separately trusted caller* must
provide its exact source-to-page crosswalk, retained from the application
source binding. We independently reissue the concrete QualifiedPacket and
rederive its current NKB2 carrier; matching only geometry or a name is not
sufficient. This establishes current factual and local reference consistency,
not the authenticity of the original physical page acquisition.
"""
from dataclasses import dataclass
from collections import deque
from threading import RLock

from ziwago.memory.native_knowledge_coordinates import CoordinateLease,RoleAddress
from ziwago.memory.native_goa_read import NativeGOARead,GOAReadReceipt
from ziwago.memory.native_knowledge_core import ROLES,digest
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier


def require(ok,message):
    if not ok:raise ValueError(message)


@dataclass(frozen=True)
class SourcePageBinding:
    """Explicit separately supplied selection (never inferred by similarity)."""
    native_address: RoleAddress
    source_address: tuple
    source_pin: str
    packet_sha: str
    owner_namespace: str


@dataclass(frozen=True)
class FactReference:
    role: str
    native_page: str
    native_event: str
    source_address: tuple
    source_owner: str
    generation: str
    epoch: int
    local_page_sha: str
    source_pin: str
    packet_sha: str
    mask: int
    actual_source_pins: tuple
    carrier_sha: str


@dataclass(frozen=True,eq=False)
class QualifiedGOAReadReceipt:
    candidate: GOAReadReceipt
    facts: tuple[FactReference,...]

    @property
    def execution_permitted(self):return False
    @property
    def physical_delivery(self):return False
    @property
    def native_utility_qualified(self):return False
    @property
    def factual_inference_permitted(self):return False  # mixed roles / candidates are not a new fact


class QualifiedFactGOA:
    """Read the source owner and native page simultaneously; never write either.

    Does not adapt NKB5's intentionally *empty* source-only native bank into
    fake acquired pages. If the explicit mapping is absent, use source-only
    observation outside this acquired-page API, not an implied authority.
    """
    def __init__(self, reader, memory, bindings):
        require(type(reader) is NativeGOARead and type(memory) is Memory,
                'actual current GOA reader and factual HKB required')
        require(type(bindings) is tuple and len(bindings)==3 and
                all(type(b) is SourcePageBinding and type(b.native_address) is RoleAddress for b in bindings) and
                tuple(b.native_address.role for b in bindings)==ROLES and
                all(type(b.source_address) is tuple and len(b.source_address)==7 for b in bindings),
                'exact independent role-to-source/page crosswalk required')
        self._reader,self._memory,self._bindings=reader,memory,bindings
        self._issued=deque(maxlen=16);self._lock=RLock()

    def _facts(self,lease,selected,packets):
        require(type(lease) is CoordinateLease and type(selected) is tuple and
                selected==tuple(b.native_address for b in self._bindings) and
                type(packets) is tuple and len(packets)==3 and all(type(q) is QualifiedPacket for q in packets),
                'wrong selected factual/page source')
        h,pages=self._reader._references(lease,selected)
        memory=self._memory
        require(memory.current() and memory.content_current(),'stale factual memory')
        refs=[]
        # Avoid repeating the expensive actual reissue/verified carrier for
        # repeated roles from the same exact factual packet, within this call.
        checked={}
        for i,(b,q,page) in enumerate(zip(self._bindings,packets,pages,strict=True)):
            require(q.address==b.source_address and q.owner==b.owner_namespace and
                    q.packet.source_pin==b.source_pin and q.packet.h_sha==b.packet_sha,
                    'wrong independently selected factual source')
            cached=checked.get(q.address)
            if cached is None:
                observed=q.validate(memory)  # actual concrete source owner/epoch/pins/status
                c,proof=carrier(memory,q.address,h.layout)  # existing fixed current NKB2 compiler
                require(proof['proof']==observed.source_pin and proof['raw_sha']==observed.h_sha and
                        tuple(proof['address'])==q.address and proof['h']==c.fingerprint,
                        'current recovered factual carrier mismatch')
                checked[q.address]=(q,observed,c)
            else:
                old,observed,c=cached;require(old==q,'conflicting factual packet for same address')
            # The entire native page must match that exact source carrier, not
            # merely one role's cosine or field bytes from an unrelated page.
            native=self._reader._view._page(page.key)
            require(native.code.fingerprint==c.fingerprint==page.event_source and
                    all(a.tobytes()==v.tobytes() for a,v in zip(native.code.fields,c.fields,strict=True)) and
                    digest(c.fields[i])==page.field_sha==digest(h.fields[i]),
                    'current local page is not the selected factual carrier')
            refs.append(FactReference(page.role,page.key,page.event_key,q.address,q.owner,q.generation,q.epoch,
                           page.page_sha,observed.source_pin,observed.h_sha,q.field_mask,tuple(q.pins),c.fingerprint))
        require(memory.current() and memory.content_current(),'factual memory changed during read')
        return tuple(refs)

    def read(self,lease,*,selected,packets,provider,role_demand,max_budget,coverage=1.):
        with self._lock:
            before=self._facts(lease,selected,packets)
            try:
                result=self._reader.read(lease,selected=selected,provider=provider,role_demand=role_demand,
                                         max_budget=max_budget,coverage=coverage)
            finally:
                require(before==self._facts(lease,selected,packets),'factual/page proof changed during GOA computation')
            receipt=QualifiedGOAReadReceipt(result,before);self._issued.append(receipt);return receipt

    def current(self,receipt,*,lease,selected,packets,provider):
        with self._lock:
            try:
                require(type(receipt) is QualifiedGOAReadReceipt and any(x is receipt for x in self._issued),'not issued by this crosswalk')
                return (receipt.facts==self._facts(lease,selected,packets) and
                        self._reader.current(receipt.candidate,lease=lease,selected=selected,provider=provider))
            except (ValueError,TypeError,AttributeError,RuntimeError,IndexError):return False
