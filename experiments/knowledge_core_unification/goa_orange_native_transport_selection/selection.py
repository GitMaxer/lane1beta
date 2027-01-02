"""N13: non-executable join of *current* N12 input receipt and G16 selection.

This never reissues or extends N12's scope. The N12 prototype has exactly
one isolated acquired page; multi-page inventory is rejected, not inferred.
No prepared native lease leaves this function. Known source only, not text
recognition, semantic evidence, or permission to expose the live organism.
"""
from dataclasses import dataclass,field
from experiments.knowledge_core_unification.goa_orange_native_transport_receipt.receipt import TransportCoordinator,require
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.audit import NativeReceipt
from experiments.knowledge_core_unification.goa_orange_integration.native_conjunctive import select_same_page
from experiments.knowledge_core_unification.goa_orange_native.role_bridge import _validate
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort
from ziwago.memory.native_knowledge_core import ROLES


@dataclass(frozen=True)
class InputSelectionObservation:
    status:str
    input_proof:str|None=None
    input_carrier:str|None=None
    acquired_event:str|None=None
    acquisition_frame_join:str|None=None
    role_refs:tuple=()
    native_bank_sha:str|None=None
    native_lineage:str|None=None
    candidate_joint_rank:float|None=None
    candidate_joint_gap:float|None=None
    qualification_calls:int=0
    semantic_witness:bool=field(default=False,init=False)
    joined_authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


def observe_selection(coordinator,inventory,memory,qualified,adapter,reader,results,*,activation,roles,min_gap=.05):
    """Use explicit whole-page current inventory and all three existing roles.

    Caller serializes both owners across the read. N12 object remains one-shot
    current, no copying/extending/refitting. The stock GOA candidate can be
    computed, but no PreparedRoleRead or other executable object is returned.
    Caller-supplied results must be issued by the live reader and qualify in
    existing G16. No search outside the explicit inventory or graph traversal.
    """
    require(type(coordinator)is TransportCoordinator and isinstance(adapter,NKB2GeometryPort),'live N12 coordinator and stock adapter required')
    inventory=tuple(inventory);roles=tuple(roles);rr=tuple(results)
    require(len(inventory)==1 and roles==ROLES and len(rr)==3,'N12 one-shot whole-page inventory and canonical separated roles required')
    r=coordinator.validate(inventory[0],memory,qualified,adapter.owner,adapter.bank,adapter.view)
    require(len(adapter.bank.pages)==1,'native inventory no longer complete')
    actual=adapter.bank.pages[0];pins=r.native_roles
    require(tuple(p.role for p in pins)==roles and all((p.key,p.revision,p.page_sha,p.event)==(actual.key,actual.revision,actual.fingerprint,actual.event)for p in pins),'inventory does not name exact acquired page')
    require(reader.bank is adapter.bank and activation.source==r.external.carrier_sha and all(x.origin_sha==r.external.carrier_sha for x in rr),'foreign origin/activation: exact observed input only')
    bank_pin=adapter.bank.fingerprint();clock=int(adapter.owner.chemistry.tick)
    out=select_same_page(adapter,reader,rr,activation=activation,min_gap=min_gap)
    if out.prepared is None:
        require(adapter.bank.fingerprint()==bank_pin and int(adapter.owner.chemistry.tick)==clock,'selection mutated bank/clock')
        coordinator.validate(r,memory,qualified,adapter.owner,adapter.bank,adapter.view)
        return InputSelectionObservation(out.status,qualification_calls=out.qualification_calls)
    prepared=out.prepared;h=_validate(adapter,prepared)
    refs=tuple(NativeReceipt(a.role,a.key,a.revision,a.page_sha,a.event,a.field_sha)for a in prepared.lease.addresses)
    require(refs==pins and h.fingerprint==r.external.carrier_sha and prepared.source==r.external.carrier_sha,'selected candidate is not exact acquisition input event')
    require(prepared.lease.bank_revision==r.native_bank_revision and prepared.lease.context_epoch==r.native_context_epoch and prepared.lease.lineage==r.native_lineage,'candidate not same native acquisition scope')
    require(len(out.common_sources)==1 and tuple(out.common_sources[0])==(actual.key,actual.zone,actual.revision,actual.event,actual.fingerprint),'candidate source outside exact caller inventory')
    coordinator.validate(r,memory,qualified,adapter.owner,adapter.bank,adapter.view)
    require(adapter.bank.fingerprint()==bank_pin and int(adapter.owner.chemistry.tick)==clock,'selection mutated bank/clock')
    return InputSelectionObservation('input_transport_candidate_only',r.external.source_proof,r.external.carrier_sha,r.event_key,r.frame_join_sha,refs,r.native_bank_sha,r.native_lineage,out.winner_rank,out.margin,out.qualification_calls)
