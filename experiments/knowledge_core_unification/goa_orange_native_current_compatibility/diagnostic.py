"""N19 current external geometry vs native input/receipt compatibility.

No new source identity bridge. Exact explicit HKB packet plus current GOA
Point; separate stock 64D carrier, separate native C/ZAP and roles. Archived
N14/N15/RACR diagnostics cannot redeem live authority. No decoder or source
training, no native delivery. The optional live N12/N13 path only compares
already-issued current observations, never grants independent N14/N15 Event
authority which is not jointly exported by those stock interfaces.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import Query,encode
from experiments.knowledge_core_unification.hkb.superposition import address
from experiments.knowledge_core_unification.goa_orange.cross_space import RegionSpec,extract
from experiments.knowledge_core_unification.goa_orange_native_transport_receipt.receipt import external,TransportCoordinator,InputTransportReceipt
from experiments.knowledge_core_unification.goa_orange_native_transport_selection.selection import observe_selection
from ziwago.memory.native_knowledge_core import Layout,ROLES
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort


def require(ok,message):
    if not ok:raise ValueError(message)


@dataclass(frozen=True)
class FreshGeometry:
    owner:str
    generation:str
    epoch:int
    address:tuple
    pins:tuple
    source_proof:str
    raw_sha:str
    field_mask:int
    carrier_sha:str
    native_layout_roles:tuple
    native_layout_width:int
    facet_labels:tuple
    direct_coordinate:tuple
    identity:str
    anchor:str
    atlas_digest:str
    query_sha:str
    frame_sha:str
    roles:tuple
    execution_permitted:bool=field(default=False,init=False)
    semantic_witness:bool=field(default=False,init=False)
    joined_authority:bool=field(default=False,init=False)


class GeometryObservationSession:
    """One exact current explicit typed source observation, local identity.

    This is a cooperative source-current diagnostic, not permission to read
    other sources or issue Native RoleAddress. Rebuild exact HKB/C observation
    on every validation. Same namespace/proof in another restored owner does
    not reuse this issued object. Caller serializes the live source.
    """
    def __init__(self,memory,qualified,spec,*,layout=Layout()):
        require(type(spec)is RegionSpec and len(spec.packets)==1 and type(layout)is Layout,'one exact caller-supplied typed local query and layout')
        self._memory,self._qualified,self._spec,self._layout=memory,qualified,spec,layout
        self._observation=self._fresh()

    def _fresh(self):
        m,q,s,layout=self._memory,self._qualified,self._spec,self._layout
        h,ext=external(m,q,layout);packet=s.packets[0];parsed=Query.parse(packet)
        require(parsed.wire()==packet and address(parsed)==ext.address and (s.scope,s.context,s.time)==ext.address[:3],'explicit query role/context/time/source substitution')
        atlas=extract(m.owner,(s,));r=atlas.regions[0]
        require(atlas.namespace==ext.owner and len(r.points)==1 and len(r.receipts)==1,'current exact observed local geometry required')
        p=r.points[0];rc=r.receipts[0];fr=rc.frame
        require(p.evidence==(rc,)and p.pins==ext.pins and fr.status=='observed'and rc.roles==ext.address and rc.packet==packet,'direct geometry/source pins differ from exact qualified input')
        require(sha256(encode(p.pins)).hexdigest()==ext.source_proof,'actual observed source proof mismatch')
        h2,e2=external(m,q,layout);require(e2==ext and h2.fingerprint==h.fingerprint,'external qualifier changed during observation')
        return FreshGeometry(ext.owner,ext.generation,ext.epoch,ext.address,ext.pins,ext.source_proof,ext.raw_sha,ext.field_mask,ext.carrier_sha,tuple(layout.roles),layout.width,s.labels,p.coordinate,p.identity,p.anchor,atlas.digest,rc.key,sha256(fr.wire()).hexdigest(),p.roles)

    @property
    def observation(self):return self._observation

    def validate(self,observation,memory,qualified,spec):
        require(observation is self._observation and memory is self._memory and qualified is self._qualified and spec is self._spec,'foreign/restored/altered observation or typed source scope')
        require(self._fresh()==observation,'stale source-current geometry observation')
        return observation


@dataclass(frozen=True)
class Compatibility:
    status:str
    geometry_anchor:str
    geometry_address:tuple
    source_proof:str
    input_carrier:str
    native_event:str|None=None
    prospective_event:str|None=None
    native_roles:tuple=()
    acquisition_frame_join:str|None=None
    missing:tuple=()
    archived_native_owner_seed:int|None=None
    archived_policy_status:str|None=None
    stock_lane_record:str|None=None
    prospective_lane_record:str|None=None
    readout_changes:int=field(default=0,init=False)
    actual_admission_performed:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)
    semantic_witness:bool=field(default=False,init=False)
    joined_authority:bool=field(default=False,init=False)


def compare_archived_policy(geometry,observation,*,memory,qualified,spec,archive_row,phase,experiment_owner):
    """Compare a *historical data-only* N15 policy, never issue a live lease."""
    require(type(geometry)is GeometryObservationSession and type(archive_row)is dict and type(experiment_owner)is int and archive_row.get('native_seed')==experiment_owner and phase in ('empty','new_distinct_overlap'),'explicit matching archive row/owner label, phase and current geometry')
    panel=archive_row[phase];policy=panel['policy']
    require(type(policy)is dict and panel.get('stock_commit_unchanged')is True and panel.get('actual_stock_page_event')==policy.get('stock_event'),'archive actual stock commit vs prospective selection differs')
    o=geometry.validate(observation,memory,qualified,spec)
    require(all(policy.get(k)is False for k in ('actual_admission_performed','execution_permitted','semantic_witness','joined_authority')),'non-executable archived policy only')
    require(policy.get('input_proof_sha')==o.source_proof and policy.get('input_carrier_sha')==o.carrier_sha,'archived input proof/carrier differs from fresh exact source')
    for key in ('stock_event','counterfactual_event'):
        event=policy.get(key)
        if event is not None:require(type(event)is str and event.split(':')[-1]==o.carrier_sha,'archived event planned carrier substitution')
    # Input proof/carrier equality is NOT same native Event authority, source
    # lane role or actual frame identity. Alternative was never committed.
    missing=('live_native_owner_and_issuer','actual_current_page_and_role_lease','immutable_current_frame_source_lane_join','prospective_policy_not_a_committed_event','no_semantic_witness')
    if policy.get('stock_lane_record')!='source':missing+=('actual_stock_acquisition_observed_existing_page_lane',)
    return Compatibility('historical_input_match_only',o.anchor,o.address,o.source_proof,o.carrier_sha,policy.get('stock_event'),policy.get('counterfactual_event'),missing=missing,archived_native_owner_seed=experiment_owner,archived_policy_status=policy.get('status'),stock_lane_record=policy.get('stock_lane_record'),prospective_lane_record=policy.get('counterfactual_lane_record'))


def compare_live_input(geometry,observation,coordinator,receipt,*,memory,qualified,spec,adapter,reader,results,activation):
    """Optional current caller-owned N12 + N13 path, readout-neutral only.

    Existing N12 actual acquisition frame receipt is preserved. N14 and N15
    detached diagnostics have NO same-current-session authority exported by
    that coordinator, so cannot promote a semantic/physical grant. No prepared
    lease leaves this function. Do not initialize/retrain an owner to satisfy
    this check. Caller owns exclusive current stock source and all receipts.
    """
    require(type(geometry)is GeometryObservationSession and type(coordinator)is TransportCoordinator and type(receipt)is InputTransportReceipt and isinstance(adapter,NKB2GeometryPort),'live N12 coordinator, exact issued receipt and existing native adapter required; archived data refused')
    o=geometry.validate(observation,memory,qualified,spec)
    r=coordinator.validate(receipt,memory,qualified,adapter.owner,adapter.bank,adapter.view)
    ext=r.external
    require((ext.owner,ext.generation,ext.epoch,ext.address,ext.pins,ext.source_proof,ext.raw_sha,ext.field_mask,ext.carrier_sha)==(o.owner,o.generation,o.epoch,o.address,o.pins,o.source_proof,o.raw_sha,o.field_mask,o.carrier_sha),'current source geometry and actual input receipt differ')
    require(tuple(r.native_roles[i].role for i in range(len(r.native_roles)))==ROLES and tuple(r.layout_roles)==o.native_layout_roles and r.layout_width==o.native_layout_width,'native role/layout substitution')
    out=observe_selection(coordinator,(r,),memory,qualified,adapter,reader,results,activation=activation,roles=ROLES)
    require(out.status=='input_transport_candidate_only'and out.acquired_event==r.event_key and out.role_refs==r.native_roles and out.acquisition_frame_join==r.frame_join_sha,'stock candidate differs from exact current input receipt')
    geometry.validate(observation,memory,qualified,spec);coordinator.validate(r,memory,qualified,adapter.owner,adapter.bank,adapter.view)
    return Compatibility('current_input_geometry_candidate_only',o.anchor,o.address,o.source_proof,o.carrier_sha,r.event_key,native_roles=r.native_roles,acquisition_frame_join=r.frame_join_sha,missing=('current_N14_independent_raw_frame_authority_not_exported_by_N12','N15_prospective_policy_not_a_committed_event','no_external_factual_native_witness'))


def compare_archived_events(a,b):
    """Two explicit archived event labels never certify a joint event."""
    require(type(a)is tuple and type(b)is tuple and len(a)==len(b)==3,'explicit archive phase/native-owner/event tuples')
    if a[2]==b[2] and a[1]!=b[1]:return 'event_key_collision_distinct_owner_refused'
    return 'historical_event_identity_unbound'
