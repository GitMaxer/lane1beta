"""Read-only cross-colour evidence inspection; never a source or route issuer.

Providers own their own live state. This adapter emits metadata references
only; no shared numeric M, observation, lane, action, score or token is created.
Every call revalidates the appropriate upstream owner/snapshot. No fallback.
Source pins check reviewed Python entrypoints (not a sandbox or attestation
against arbitrary changes inside the same process).
"""
from dataclasses import dataclass
from hashlib import sha1,sha256
from pathlib import Path
import importlib
import importlib.util
import json

PINS={
    # NKB2/RACR shared aa05ed1, same core as cb88132.
    'ziwago.memory.native_knowledge_coordinates':'f19189b0ac1cc8e8b8f1e6925d9c684701e4f44f',
    'ziwago.memory.native_knowledge_core':'567c6456afabd49adf919f30be2b02cfb153eca4',
    'ziwago.memory.native_knowledge_port':'446c8120ab97bc2c6196780921943cd4a1e4118d',
    # Ultimate 61f35ac (separate branch, no donor runtime overwrite).
    'hkb.core':'c12d8d80ba42bc11f46d0aafb0dc9f00253e2f31',
    'hkb.semantic':'204104f9725a9d05a54ce939d13373a87bbe46e5',
    # Orange shared hardened bridge; owner unchanged from A99.
    'experiments.knowledge_core_unification.orange_spatial_atlas.spatial_geometry_bridge':'33b8b0418ba94b3621df5477c330596d4295021f',
    'experiments.knowledge_core_unification.orange_spatial_atlas.continuous_atlas_owner':'4c4edf5791df72a3c8e600a452bd5e3aa207b729',
    # Purple shared hardened coordinator; envelope unchanged from donor.
    'experiments.knowledge_core_unification.purple_hkb_multiview_contract_jan01.feature_context_coordinator':'e40253e51f02fc3464a1267636285c3d27186a6e',
    'experiments.knowledge_core_unification.purple_hkb_multiview_contract_jan01.envelope':'a9bcc16e5929aa33e18af74364c1af994a03f80b',
    # Yellow donor 4fbd2a unchanged on shared.
    'experiments.knowledge_core_unification.yellow.y427.authority':'a6191db78ced2d383eefe5c62047468455cc9b2e',
    'experiments.knowledge_core_unification.hkb.superposition':'7064eb27271624894694d6fe8aa2c405cf2a118f',
    'experiments.knowledge_core_unification.hkb.joint':'61c3c941f86465550a1c529ea6fd1336ee4c7753',
    'experiments.knowledge_core_unification.hkb.contract':'c13a5cf68d66ebaa5989c11f8b78a0e19bf90292',
}
PREFIX='experiments.knowledge_core_unification.'
ORANGE=PREFIX+'orange_spatial_atlas.spatial_geometry_bridge'
PURPLE=PREFIX+'purple_hkb_multiview_contract_jan01.feature_context_coordinator'
YELLOW=PREFIX+'yellow.y427.authority'
NKB='ziwago.memory.native_knowledge_coordinates'
# The upstream Purple script explicitly imports these siblings top-level.
# Only their exact pinned files are accepted, never lookalike module names.
PINS['feature_context_coordinator']=PINS[PURPLE]
PINS['envelope']=PINS[PREFIX+'purple_hkb_multiview_contract_jan01.envelope']
PINS['authority']=PINS[YELLOW]

class Refusal(ValueError):
    """No alternate provider or closure is tried after any refusal."""

def require(test,reason):
    if not test:raise Refusal(reason)

def blob_pin(path):
    b=Path(path).read_bytes()
    return sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()

def exact_module(name):
    require(name in PINS,'unregistered provider')
    try:
        spec=importlib.util.find_spec(name)
        require(spec is not None and type(spec.origin) is str and spec.origin.endswith('.py'),
                'provider unavailable')
        require(blob_pin(spec.origin)==PINS[name],'reviewed provider source drift')
        m=importlib.import_module(name)
        require(type(m.__file__) is str and blob_pin(m.__file__)==PINS[name],
                'loaded provider source drift')
        return m
    except (ImportError,OSError,AttributeError) as e:
        raise Refusal('provider unavailable') from e

def pinned(*names):
    return tuple(exact_module(n) for n in names)

def module_for_class(value,qualified,cls,alias):
    # Respect the exact module/class identity of upstream's CLI imports.
    name=type(value).__module__
    require(name in (qualified,alias),'foreign provider object')
    module=exact_module(name)
    require(type(value) is getattr(module,cls,None),'foreign provider class')
    return module

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def identity(value):
    return sha256(canonical(value)).hexdigest()

@dataclass(frozen=True)
class EvidenceRef:
    provider:str
    kind:str
    status:str
    current_cut_sha256:str
    evidence_sha256:str
    # Metadata describes individual references, never vectors or source facts.
    metadata:bytes
    source_authority:bool=False
    execution_permitted:bool=False
    native_event:bool=False

    def __post_init__(self):
        require(type(self.metadata) is bytes,'immutable metadata')
        require(self.source_authority is False and self.execution_permitted is False
                and self.native_event is False,'inspection cannot issue authority')

def _ref(provider,kind,status,cut,evidence,metadata):
    return EvidenceRef(provider,kind,status,identity(cut),identity(evidence),canonical(metadata))

def ultimate_observed(world,*,current_world,expected_version,scope,subject,role):
    """Current immutable Map lookup, no learned law/proposal as observation.

    The caller owns current_world and is responsible for a genuine live
    snapshot. Ultimate Map has content versions, not a monotone ABA clock.
    Object identity rejects a rebuilt equal-looking snapshot in this call.
    """
    (m,)=pinned('hkb.core')
    require(type(world) is m.Map and current_world is world
            and world.version==expected_version,'stale/foreign Map snapshot')
    # Validate canonical map independently, not only its version label.
    require(m.digest(world.dump())==expected_version,'map version does not match contents')
    require(role in world.schema and world.entities.get(subject)==world.schema[role].domain,
            'ill-typed observed query')
    rows=world.lookup(scope,subject,role)
    require(bool(rows) and len({f.obj for f in rows})==1,'unknown or competing observations')
    require(all(type(f) is m.Fact and f.origin=='observation' and world.records.get(f.key) is f
                for f in rows),'non-observational or altered source evidence')
    # Do not export the answer/object. Metadata identifies exact witness keys.
    cut=[expected_version,scope,subject,role]
    proof=[vars(f) for f in rows]
    return _ref('ultimate','observed_reference','observed',cut,proof,
                dict(scope=scope,subject=subject,role=role,source_keys=[f.key for f in rows]))

def ultimate_proposals(world,*,current_world,expected_version,panel,model,calibration):
    """Recompute a fixed verified proposal panel from actual model inputs.
    Outcome remains hypothetical even when the predicted class is correct.
    """
    core,sem=pinned('hkb.core','hkb.semantic')
    require(type(world) is core.Map and current_world is world
            and world.version==expected_version and core.digest(world.dump())==expected_version,
            'stale/foreign Map snapshot')
    require(type(panel) is sem.Panel and type(model) is sem.SemanticModel
            and type(calibration) is sem.Calibration,'exact Ultimate model objects required')
    require(panel.version==expected_version and panel==panel.view.extract(world,panel.queries),
            'altered panel or stale evidence')
    proposals=model.propose(panel,calibration)
    refs=[]
    for p in proposals:
        require(type(p) is sem.Proposal and p.snapshot==expected_version
                and p.origin=='inferred','invalid inferred proposal')
        kind={'hypothesis':'hypothetical_geometry','ambiguous':'competing_hypothetical_geometry',
              'no_support':'unavailable_geometry','withheld':'unavailable_geometry'}.get(p.status)
        require(kind is not None,'unknown proposal status')
        refs.append(_ref('ultimate',kind,p.status,[expected_version,p.scope,p.subject,p.relation],
                         vars(p),dict(source_keys=list(p.evidence),candidate_count=len(p.choices))))
    return tuple(refs)

def orange_spatial(bridge,lease,packet,*,source_pin,chart_pin,width,kind,adapter_pin):
    """Live A99 verification, metadata_only. No direct SPA1 -> cue64 cast."""
    provider,_=pinned(ORANGE,PREFIX+'orange_spatial_atlas.continuous_atlas_owner')
    require(type(bridge) is provider.SpatialGeometryBridge,'actual A99 bridge required')
    p=bridge.verify(lease,packet)
    receipt=bridge.inspect_receiver(lease,p,consumer='post_ca3',schema='atlas.spatial.v1',
                 source_pin=source_pin,chart_pin=chart_pin,width=width,kind=kind,adapter_pin=adapter_pin)
    require(type(receipt) is provider.SpatialReference and receipt.status=='metadata_only'
            and receipt.authority is False and receipt.execution_permitted is False,
            'unexpected A99 permission/status')
    require(bridge.verify(lease,p).wire()==p.wire()
            and sha256(p.wire()).hexdigest()==receipt.wire_sha,'stale/altered A99 packet')
    return _ref('orange','spatial_metadata_only',receipt.status,
                [p.scope,p.context,p.identity,p.epoch,p.source_pin,p.chart_pin],
                receipt.wire_sha,dict(schema=receipt.schema,width=p.width,kind=p.kind,
                                      adapter_pin=receipt.consumer_pin))

_PURPLE_KINDS=frozenset(('observed_geometry','unavailable_geometry','candidate_associated_geometry_proof',
                        'hypothetical_geometry','competing_hypothetical_geometry',
                        'path_geometry_proof_reference','role_pair_path_geometry_proof_reference'))

def purple_envelope(raw,owner,reads,factors,local,paths,inputs):
    """Revalidate exact provider proof instead of trusting a detached hash.
    Return all independent references; do not choose/merge any candidate.
    """
    p=module_for_class(owner,PURPLE,'Coordinator','feature_context_coordinator')
    # normalized imported by the actual coordinator is the reviewed envelope.
    env=exact_module(p.normalized.__module__)
    require(p.normalized is env.normalized and type(raw) is bytes,'actual Purple owner/proof required')
    exact_module(PREFIX+'hkb.contract')
    result=p.receive(raw,owner,reads,factors,local,paths,inputs)
    require(result=={'status':'verified_separate_evidence_only'},'Purple exact current proof refused')
    wire=p.decode(raw,p.MAX_WIRE)
    require(wire['source_authority'] is False and wire['execution_permitted'] is False,
            'forbidden envelope permission')
    cut=wire['binding_source_cut'];owner_id=wire['binding_owner']
    require(cut==list(owner.current_source()),'Purple source cut changed')
    refs=[]
    for row in wire['lanes']['blue']:
        k=row['kind'];obs=row['ordinal_from_actual_source']
        require(k in _PURPLE_KINDS and type(obs) is bool
                and obs==(k=='observed_geometry')
                and row['source_authority'] is False and row['execution_permitted'] is False,
                'invalid Purple evidence class')
        refs.append(_ref('purple',k,row['status'],[owner_id,cut],
                         [wire['evidence_sha256'],row['evidence_path']],
                         dict(origin=row['origin'],evidence_path=row['evidence_path'],
                              ordinal_from_actual_source=obs)))
    require(cut==list(owner.current_source()),'Purple source cut changed during inspection')
    return tuple(refs)

def yellow_factual(memory,qualified):
    """Call the actual QualifiedPacket.validate, not packet-shape checking."""
    p=module_for_class(qualified,YELLOW,'QualifiedPacket','authority')
    m,_,contract=pinned(PREFIX+'hkb.superposition',PREFIX+'hkb.joint',PREFIX+'hkb.contract')
    require(type(memory) is m.Memory,'actual Yellow factual owner required')
    qualified.validate(memory)
    require(memory.current() and memory.content_current(),'stale Yellow source generation')
    cut=[qualified.owner,qualified.generation,qualified.epoch,qualified.width]
    proof=sha256(contract.encode(list(qualified.pins))).hexdigest()
    return _ref('yellow','addressed_source_reference','verified_factual_packet',cut,
                [proof,qualified.address,qualified.field_mask],dict(field_mask=qualified.field_mask,
                width=qualified.width,pin_count=len(qualified.pins)))

def nkb2_plan(view,lease,activation,*,owner,bank,input_source,expected_lineage,expected_revision,expected_epoch):
    """One immutable lease already acquired at the window boundary.
    Route proposal only; this NEVER creates a new activation or dispatches.
    It cannot be used to replace a different original input_source.
    """
    m,c,_=pinned(NKB,'ziwago.memory.native_knowledge_core','ziwago.memory.native_knowledge_port')
    require(type(view) is m.CoordinateView and type(lease) is m.CoordinateLease
            and type(activation) is c.Activation,'actual NKB2 view/lease/activation required')
    h=view.validate(lease,owner=owner,bank=bank)
    require(h.fingerprint==input_source==activation.source
            and lease.lineage==expected_lineage and lease.bank_revision==expected_revision
            and lease.context_epoch==expected_epoch,'different source or stale window lease')
    before=bank.fingerprint()
    # Existing native provider chooses active/deferred. No fallback to source.
    plan=m.plan_role_read(view,lease,activation)
    view.validate(lease,owner=owner,bank=bank)
    require(bank.fingerprint()==before and plan.operator_calls==0
            and plan.lineage==lease.lineage,'read changed authoritative state')
    addresses=lambda a:[a.role,a.key,a.revision,a.page_sha,a.event,a.field_sha]
    active=[]
    for route in plan.routes:
        a,l=route.address,route.lane
        require(l.record==a.key and l.kind==a.role and route.zone in activation.zones,
                'non-authorized or fallback route')
        active.append(dict(address=addresses(a),zone=route.zone,weight=l.weight,
                           geometry=c.digest(l.values)))
    deferred=[addresses(a) for a in plan.deferred]
    require(len(active)+len(deferred)==len(lease.addresses),'lost role disposition')
    return _ref('nkb2','role_plan_only','planned_not_delivered',
                [lease.lineage,lease.bank_revision,lease.context_epoch,input_source,before],
                [active,deferred],dict(active=active,deferred=deferred,
                                       interaction_indices=list(plan.interaction_indices)))
