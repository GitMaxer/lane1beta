"""Current same-owner C read -> live role address preparation.

External KnowledgeBody atlas receipts are deliberately not accepted here.
Only the existing NativeKnowledgeCore / CoordinateView authority may issue
RoleAddress. A geometric candidate is not verified truth or permission to
activate a decoder; the downstream bridge defaults to observe.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import json,math
from ..goa_orange_reading.reading import LocalReadingSession
from ..goa_orange_reading.role_screen import PreparedRoleSession
from ..goa_orange_native.role_bridge import prepare_native_read,PreparedRoleRead
from ziwago.memory.native_knowledge_core import ROLES
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort

@dataclass(frozen=True)
class NativeSelection:
    status:str
    prepared:PreparedRoleRead|None=None
    margins:tuple[float|None,...]=()
    sources:tuple[tuple,...]=()
    qualification_calls:int=0
    execution_permitted:bool=field(default=False,init=False)


def select_native_roles(adapter,reading,results,*,min_gap=.05,activation=None):
    """Use certified role-specific threshold-top-k results, never detached maps.

    At least two ranks retained, or a complete threshold set, to reject a
    near tie. Distinct role reads must share the original cue and stock ZAP
    activation. A role-specific contextual phase may differ; its fingerprint
    is kept separately. We neither change ZAP nor inject transformed vectors.
    Caller serializes the live owner against writers. Counts are *only* the
    additional explicit reader qualification enumerations; native prepare
    has its own existing authority checks, not included or hidden as avoided.
    """
    if not isinstance(adapter,NKB2GeometryPort) or type(reading) not in (LocalReadingSession,PreparedRoleSession) or reading.bank is not adapter.bank:
        raise ValueError('same live native bank required')
    rr=tuple(results)
    if len(rr)!=3 or not math.isfinite(min_gap) or min_gap<=0:raise ValueError('three roles and positive finite margin required')
    # One live authority census for all three issued receipts; no cached
    # permission reuse across native selections.
    rr=tuple(reading.qualify_results(*rr,activation=activation));calls=1
    r0=rr[0]
    sig=lambda r:(r.origin_sha,r.bank_revision,r.activation_zones,r.activation_weights,r.activation_pin)
    if r0.activation_pin is None or any(sig(r)!=sig(r0) for r in rr) or any(r.active_roles!=(i,) for i,r in enumerate(rr)):
        raise ValueError('nonconforming role queries or ZAP activation')
    margins=[]; winners=[]
    for r in rr:
        if not r.certified_global_topk or (r.limit is not None and r.limit<2 and not r.complete_threshold_set):
            return NativeSelection('incomplete_role_read',qualification_calls=calls)
        if not r.hits:return NativeSelection('unobserved_role_candidate',qualification_calls=calls)
        hit=r.hits[0]
        if not math.isfinite(hit.rank) or hit.rank<=0:return NativeSelection('nonpositive_role_candidate',qualification_calls=calls)
        gap=hit.rank-r.hits[1].rank if len(r.hits)>1 else None
        if gap is not None and gap<min_gap:return NativeSelection('ambiguous_role_candidate',qualification_calls=calls)
        margins.append(gap);winners.append(hit)
    addresses=tuple(adapter.view.address(h.page.key,role)for h,role in zip(winners,ROLES))
    for a,h in zip(addresses,winners):
        if (a.key,a.revision,a.event,a.page_sha)!=(h.source[0],h.source[2],h.source[3],h.source[4]):raise ValueError('source changed during address selection')
    evidence=dict(origin=r0.origin_sha,bank_revision=r0.bank_revision,activation_zones=r0.activation_zones,activation_weights=r0.activation_weights,activation_pin=r0.activation_pin,
                  roles=[dict(role=role,source=h.source,orientation=r.orientation_sha,oriented=r.oriented_sha,rank=h.rank,threshold=r.threshold,margin=gap)for role,h,r,gap in zip(ROLES,winners,rr,margins)])
    advisory=sha256(json.dumps(evidence,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    prepared=prepare_native_read(adapter,addresses,atlas_digest=advisory)
    return NativeSelection('candidate_only',prepared,tuple(margins),tuple(h.source for h in winners),calls)
