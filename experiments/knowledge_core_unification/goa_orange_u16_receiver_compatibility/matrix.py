"""N20 exact actual HKB-U16 observed-row prerequisites vs Orange source.

No proof search, no native binding creation, no stock session, no decoder.
A current HKB-U16 Map/Fact row and current GOA source observation are
separate authorities. New Yellow source/physical guards require an external
production acquisition authenticator; this module never fabricates it.
"""
from dataclasses import dataclass,field,fields
from experiments.knowledge_core_unification.goa_orange_native_current_compatibility.diagnostic import GeometryObservationSession


def require(ok,message):
    if not ok:raise ValueError(message)


@dataclass(frozen=True)
class MapRowObservation:
    owner_label:str
    generation:str
    scope_version:str
    fact_pin:tuple
    fact_fields:tuple
    map_has_native_owner_epoch:bool=field(default=False,init=False)
    proof_replayed:bool=field(default=False,init=False)
    production_association_permitted:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


class MapRowSession:
    """Direct actual Map row identity, not proof replay or producer authority.

    ``core`` and ``yellow`` are the already pinned actual source modules
    supplied by the diagnostic caller. The Map is immutable value content;
    same-content new Map object is not the previous live cut. Owner label is
    caller-supplied SnapshotPin metadata, not owner epoch authenticated by Map.
    """
    def __init__(self,core,yellow,world,snapshot,pin):
        require(type(world)is core.Map and type(snapshot)is yellow.SnapshotPin and type(pin)is yellow.FactPin,'actual pinned HKB-U16 Map and Yellow typed pin required')
        self._core,self._yellow,self._world,self._snapshot,self._pin=core,yellow,world,snapshot,pin
        self._observation=self._fresh()

    def _fresh(self):
        w,s,p=self._world,self._snapshot,self._pin
        require(s.generation==w.version and s.scope_version==w.scope_versions.get(s.context) and p.version==s.generation and p.scope_version==s.scope_version and p.context==s.context,'current Map generation/scope pin mismatch')
        row=w.records.get(p.id);role=w.schema.get(p.predicate)
        require(type(row)is self._core.Fact and type(role)is self._core.Role,'no exact current typed observation row')
        require((row.key,row.scope,row.subject,row.role,row.obj,row.source,row.origin)==(p.id,p.context,p.subject,p.predicate,p.object,p.source,'observation')and p.status=='observation'and p.polarity==1 and p.functional==role.functional and (w.entities.get(row.subject),w.entities.get(row.obj))==(role.domain,role.target),'current observed FactPin row/role/group mismatch')
        return MapRowObservation(s.owner,s.generation,s.scope_version,p.key,tuple(f.name for f in fields(row)))

    @property
    def observation(self):return self._observation

    def validate(self,obs,world,snapshot,pin):
        require(obs is self._observation and world is self._world and snapshot is self._snapshot and pin is self._pin,'same-content/foreign/restored Map or detached row observation')
        require(self._fresh()==obs,'stale direct observed row');return obs


@dataclass(frozen=True)
class PrerequisiteMatrix:
    map_observed_row:MapRowObservation
    orange_owner:str
    orange_address:tuple
    orange_pins:tuple
    orange_anchor:str
    orange_source_proof:str
    orange_carrier:str
    required_external_producer:tuple=field(default=('exact actual Map fact/owner/epoch to KnowledgeBody event/source/role address association','current external source proof with five-component pins and explicit context/time/direction','actual native Page/RoleAddress/Event/issuer and selected acquisition-time source lane/raw frame','independent acquired-source authenticator','exclusive monotonic owner/clock incarnation cut','independent law authority if conditional'),init=False)
    missing_map_fields:tuple=field(default=('live_owner_namespace_and_epoch','source_id_revision_raw_claim_digest','distinct_valid_time_and_predicate_role_direction','actual_native_event_and_acquisition_lane_frame'),init=False)
    status:str=field(default='separate_current_observations_no_production_association',init=False)
    native_ticks:int=field(default=0,init=False)
    graph_search_calls:int=field(default=0,init=False)
    source_identity_joined:bool=field(default=False,init=False)
    production_association_permitted:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


def audit_current(map_session,map_obs,*,world,snapshot,fact_pin,geometry,geometry_obs,memory,qualified,spec):
    """Exact independent current row and geometry, never manufacture link."""
    require(type(map_session)is MapRowSession and type(geometry)is GeometryObservationSession,'current actual Map and separate GOA source sessions required')
    row=map_session.validate(map_obs,world,snapshot,fact_pin);g=geometry.validate(geometry_obs,memory,qualified,spec)
    map_session.validate(map_obs,world,snapshot,fact_pin);geometry.validate(geometry_obs,memory,qualified,spec)
    return PrerequisiteMatrix(row,g.owner,g.address,g.pins,g.anchor,g.source_proof,g.carrier_sha)


def refuse_native_claim(matrix):
    require(type(matrix)is PrerequisiteMatrix,'explicit prerequisite matrix required')
    raise ValueError('no independent Map-to-actual HKB source event/native acquisition authenticator; cannot issue ObservedSourceClaim, NativeBinding, or physical cut')
