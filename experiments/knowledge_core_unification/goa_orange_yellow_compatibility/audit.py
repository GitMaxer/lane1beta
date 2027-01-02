"""N16 strict schema/read compatibility audit, not a Yellow–Orange bridge.

Only caller-supplied ordered Yellow Request inventory + direct current row
callbacks (no proof dispatch/graph search/lanes callback), separately explicit
Orange typed current query + QualifiedPacket. Even two internally coherent
inventories cannot authenticate an identity association. No graph path or
Orange query is derived from the other schema; no geometry or lease returned.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import Query,encode
from experiments.knowledge_core_unification.hkb.superposition import address
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket

GAP=('yellow_fact_to_hkb_source_event_identity','yellow_snapshot_to_live_hkb_owner_generation_epoch','explicit_scope_context_time_role_direction','source_id_revision_group_raw_sha_claim_sha','qualified_hkb_field_mask_raw_sha_source_proof','orange_anchor_and_direct_target_query_packet','native_actual_event_lane_and_frame_link_if_requested')


def require(ok,message):
    if not ok:raise ValueError(message)


def _text(x):return type(x)is str and bool(x.strip())and '\0'not in x and len(x.encode())<=256

def _sha(x):return type(x)is str and len(x)==64 and not set(x)-set('0123456789abcdef')


def snapshot_key(s):
    key=tuple(getattr(s,k,None)for k in('owner','generation','context','scope_version'))
    require(all(_text(v)for v in key),'explicit bounded Yellow snapshot fields required');return key


def fact_key(f):
    key=tuple(getattr(f,k,None)for k in('id','subject','predicate','object','context','source','version','polarity','status','functional','scope_version'))
    require(all(_text(v)for v in (*key[:7],key[8],key[10]))and type(key[7])is int and key[7]==1 and key[8]=='observation'and type(key[9])is bool,'explicit positive observed Yellow FactPin required')
    return key


@dataclass(frozen=True)
class YellowInventory:
    snapshot:tuple
    declared_status:str
    proof_key:str
    ordered_support:tuple
    ordered_guards:tuple
    direct_row_checks:int
    proof_replayed:bool=field(default=False,init=False)
    derived_head_observed:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class OrangeObservation:
    owner:str
    generation:str
    epoch:int
    address:tuple
    pins:tuple
    field_mask:int
    source_proof:str
    raw_sha:str
    query_sha:str
    frame_sha:str
    identity:str
    anchor:str
    events:tuple
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class CompatibilityAudit:
    yellow:YellowInventory
    orange:OrangeObservation
    missing_cross_authority:tuple=field(default=GAP,init=False)
    status:str=field(default='unbound_cross_authority',init=False)
    request_generation_permitted:bool=field(default=False,init=False)
    source_identity_joined:bool=field(default=False,init=False)
    native_authority:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


def _inspect_yellow(request,get_snapshot,get_fact):
    # Read-only structural interface for a *detached inventory*. No claim of
    # authenticity of arbitrary Python objects/callbacks. In actual Yellow
    # caller, these resolve its current SnapshotPin and exact FactPin by ID.
    require(all(hasattr(request,k)for k in ('snapshot','status','proof_key','support','guards')) and callable(get_snapshot)and callable(get_fact),'explicit Yellow inventory and direct read callbacks required')
    snap=snapshot_key(request.snapshot)
    require(request.status in ('fact','derived')and _sha(request.proof_key),'only explicit declared observed/conditional proof inventory')
    support,guards=request.support,request.guards
    require(type(support)is tuple and type(guards)is tuple and 1<=len(support)+len(guards)<=32 and bool(support),'bounded ordered proof leaves')
    ss=tuple(fact_key(f)for f in support);gg=tuple(fact_key(f)for f in guards)
    require(len({x[0]for x in ss})==len(ss)and len({x[0]for x in gg})==len(gg),'duplicate inventory fact')
    require(all((x[4],x[6],x[10])==(snap[2],snap[1],snap[3])for x in ss+gg),'foreign/stale inventory scope/generation')
    if request.status=='fact':require(len({x[1:4]for x in ss})==1,'one explicitly declared assertion only')
    require(snapshot_key(get_snapshot())==snap,'stale Yellow snapshot')
    for key in ss+gg:
        f=get_fact(key[0]);require(f is not None and fact_key(f)==key,'current Yellow direct row/source/role differs')
    require(snapshot_key(get_snapshot())==snap,'Yellow snapshot changed during inventory read')
    return YellowInventory(snap,request.status,request.proof_key,ss,gg,len(ss)+len(gg))


def _inspect_orange(memory,qualified,packet):
    require(type(qualified)is QualifiedPacket and type(packet)is bytes,'explicit current Orange packet and typed query required')
    qualified.validate(memory);q=Query.parse(packet)
    require(address(q)==qualified.address and q.wire()==packet,'caller query scope/time/direction differs from current qualified packet')
    body=memory.owner;frame=body.read(packet)
    require(frame.status=='observed'and frame.identity is not None and frame.anchor is not None and frame.pins==qualified.pins,'direct current Orange evidence differs from qualified source pins')
    require(all(len(p)==5 for p in frame.pins)and sha256(encode(frame.pins)).hexdigest()==qualified.packet.source_pin,'five-component HKB proof required')
    require(frame.query_sha==sha256(packet).hexdigest(),'direct Orange query frame mismatch')
    qualified.validate(memory)
    return OrangeObservation(qualified.owner,qualified.generation,qualified.epoch,qualified.address,qualified.pins,qualified.field_mask,qualified.packet.source_pin,qualified.packet.h_sha,frame.query_sha,sha256(frame.wire()).hexdigest(),frame.identity,frame.anchor,frame.events)


def audit_explicit(request,*,get_snapshot,get_fact,memory,qualified,packet):
    """Both inventories revalidated independently, never linked.

    This is not a proof verifier or graph search: caller supplies ordered
    Yellow leaves and direct by-ID current callbacks. No ``verify_proof``,
    ``lanes``, path expansion, or source mapping callback is invoked. Orange
    Query is itself supplied; the adapter cannot generate G29/G33/G39/G41
    candidate anchors, map factors, typed packets, or native RoleAddresses.
    Caller serializes the live authorities; separate schema audit only.
    """
    y=_inspect_yellow(request,get_snapshot,get_fact)
    o=_inspect_orange(memory,qualified,packet)
    y2=_inspect_yellow(request,get_snapshot,get_fact)
    require(y==y2,'Yellow inventory changed during independent Orange read')
    qualified.validate(memory)
    y=YellowInventory(y.snapshot,y.declared_status,y.proof_key,y.ordered_support,y.ordered_guards,y.direct_row_checks*2)
    return CompatibilityAudit(y,o)


def refuse_target_generation(audit):
    require(type(audit)is CompatibilityAudit,'schema audit required')
    raise ValueError('no verified cross-authority identity: cannot generate Orange target/anchor/map/native role from Yellow proof inventory')
