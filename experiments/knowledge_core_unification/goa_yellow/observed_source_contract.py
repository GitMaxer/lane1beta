"""Proof-neutral observed-leaf external source consistency checks.

Caller must independently verify its own complete proof envelope, exact
selected value and ordered receipt occurrences, and current owner cut. This
helper only verifies one externally supplied actual acquired Page/Event/role
association. Matching source hashes, Event values and vectors do not prove
physical occurrence; external acquisition authentication is mandatory.
No native or graph authority is manufactured. No stock scheduler is called.
"""
from dataclasses import dataclass
from .goa_native import FactPin,NativeBinding,_sha
from .nested_handoff import DAGSource  # existing native-source metadata only

@dataclass(frozen=True,slots=True)
class ObservedSourceClaim:
    """Independent external association for one distinct actual Fact row."""
    fact:FactPin
    native:DAGSource
    event:object
    observed_event_receipt:str

@dataclass(frozen=True,slots=True)
class VerifiedObservedSource:
    source:DAGSource
    page_key:str
    event_key:str
    observed_event_receipt:str
    @property
    def execution_permitted(self):return False
    @property
    def production_association_permitted(self):return False


def verify_observed_source(*,world,snapshot,expected_fact,expected_group,claim:ObservedSourceClaim,
                           native_owner,bank,lease,activation,binding,cut_tick,authenticate):
    """Return exact source consistency only after external event auth.

    ``authenticate(claim,page)`` is caller's current owner acquisition ledger
    verification of both HKB fact mapping and actual local observed Event;
    unknown provider Boolean or detached hash cannot establish that authority.
    Caller performs live cut and ordered multi-leaf uniqueness checks before/
    after this bounded operation; this function never opens a stock session.
    """
    from ziwago.memory.native_knowledge_core import Event,NativeKnowledgeCore
    from ziwago.memory.native_knowledge_coordinates import CoordinateLease
    if (type(expected_fact) is not FactPin or type(claim) is not ObservedSourceClaim or type(claim.fact) is not FactPin or
        type(claim.native) is not DAGSource or type(claim.event) is not Event or type(binding) is not NativeBinding or
        type(bank) is not NativeKnowledgeCore or type(lease) is not CoordinateLease or native_owner is None or
        not callable(authenticate) or type(cut_tick) is not int or cut_tick<0 or
        claim.fact!=expected_fact or binding.fact!=expected_fact):raise ValueError('explicit current observed source claim required')
    p=claim.fact;s=claim.native;e=claim.event
    f=world.records.get(p.id);role=world.schema.get(p.predicate)
    if (f is None or role is None or (f.key,f.scope,f.subject,f.role,f.obj,f.source,f.origin)!=(p.id,p.context,p.subject,p.predicate,p.object,p.source,'observation') or
        p.status!='observation' or p.polarity!=1 or p.functional!=role.functional or
        (world.entities.get(p.subject),world.entities.get(p.object))!=(role.domain,role.target) or
        p.version!=snapshot.generation or p.scope_version!=snapshot.scope_version or p.context!=snapshot.context or
        p.source!=expected_group or (s.fact_id,s.group)!=(p.id,p.source)):
        raise ValueError('external source incorrectly bound to current HKB row/group')
    _sha(s.receipt_sha);_sha(claim.observed_event_receipt)
    page=next((x for x in bank.pages if x.key==binding.page_key),None)
    if (page is None or (page.key,page.revision,page.fingerprint,page.event,page.zone)!=(binding.page_key,binding.page_revision,binding.page_sha,binding.page_event,binding.zone) or
        e.key!=page.event or e.zone!=page.zone or e.source!=page.code.fingerprint or e.tick>cut_tick or
        not e.local_delivery or e.spikes<=0 or e.mesh_tags<=0 or e.energy<bank.min_energy):
        raise ValueError('no matching eligible current acquired Page/local Event receipt')
    addresses=tuple((a.key,a.role,a.revision,a.page_sha,a.event,a.field_sha) for a in lease.addresses)
    if (s.addresses!=addresses or s.activation_source!=lease.h.fingerprint or s.lineage!=lease.lineage or
        s.context_epoch!=lease.context_epoch or lease.bank_revision!=bank.revision or
        (s.active,s.weights,s.energy)!=(activation.zones,activation.weights,activation.energy)):
        raise ValueError('foreign or stale supplied lease association')
    if authenticate(claim,page) is not True:raise ValueError('independent acquired-source/event authority refused')
    return VerifiedObservedSource(s,page.key,e.key,claim.observed_event_receipt)
