"""N11 read-only negative cross-authority audit, NOT a source bridge.

A live external QualifiedPacket and a live native coordinate lease can each
be valid while carrying identical geometry from different sources/revisions.
This function NEVER returns a joined lease, source grant or execution route.
It only exposes separate receipts and geometry equality/mismatch. Existing
Yellow typed packet authority is consumed, not reimplemented or searched.
"""
from dataclasses import dataclass,field
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory.native_knowledge_core import ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateLease


@dataclass(frozen=True)
class ExternalReceipt:
    owner:str
    generation:str
    epoch:int
    width:int
    binding_seed:int
    address:tuple
    pins:tuple
    field_mask:int
    source_proof:str
    raw_sha:str
    carrier_sha:str


@dataclass(frozen=True)
class NativeReceipt:
    role:str
    key:str
    revision:int
    page_sha:str
    event:str
    field_sha:str


@dataclass(frozen=True)
class GapObservation:
    status:str
    external:ExternalReceipt
    native:tuple[NativeReceipt,...]
    native_bank_revision:int
    native_context_epoch:int
    native_lineage:str
    native_carrier:str
    same_page:bool
    geometry_equal:bool
    joined_authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


def audit_unbound(memory,qualified,adapter,lease):
    """Strictly compare two *separate* current source authorities.

    This is not a request for auto-lookup: an exact current QualifiedPacket
    and native lease are both supplied by caller. Even exact carrier equality
    cannot certify a link. No new key, external authority, write or GOA route.
    """
    if type(qualified)is not QualifiedPacket or not isinstance(adapter,NKB2GeometryPort)or type(lease)is not CoordinateLease:
        raise ValueError('explicit current external packet and native lease required')
    qualified.validate(memory);before=adapter.bank.fingerprint();h_native=adapter.validate(lease)
    h_external,p=carrier(memory,qualified.address,adapter.bank.layout)
    if (p['proof'],p['raw_sha'],tuple(p['address']),p['h'])!=(qualified.packet.source_pin,qualified.packet.h_sha,qualified.address,h_external.fingerprint):raise ValueError('carrier source receipt mismatch')
    if tuple(a.role for a in lease.addresses)!=ROLES:raise ValueError('canonical separate native roles required')
    refs=tuple(NativeReceipt(a.role,a.key,a.revision,a.page_sha,a.event,a.field_sha)for a in lease.addresses)
    same=len({(r.key,r.revision,r.page_sha,r.event)for r in refs})==1
    equal=h_native.layout==h_external.layout and h_native.fingerprint==h_external.fingerprint
    qualified.validate(memory);adapter.validate(lease)
    if adapter.bank.fingerprint()!=before:raise ValueError('native bank changed during read-only audit')
    ext=ExternalReceipt(qualified.owner,qualified.generation,qualified.epoch,qualified.width,qualified.binding_seed,qualified.address,qualified.pins,qualified.field_mask,p['proof'],p['raw_sha'],p['h'])
    status='mixed_native_unbound'if not same else 'geometry_equal_but_source_unbound'if equal else 'geometry_different_and_source_unbound'
    return GapObservation(status,ext,refs,lease.bank_revision,lease.context_epoch,lease.lineage,h_native.fingerprint,same,equal)
