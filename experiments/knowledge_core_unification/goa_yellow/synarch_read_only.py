"""Explicit, detached HKB structural read interface for the GOA coordinator.

The only accepted data source is the donor's pinned exact HKB Map/read binding
and a caller-owned canonical admission lease for that very instance. This is
not an external source, current physical clock, HKB-write or native authority.
All numerical graph bounds and conditional paths preserve their original
epistemic type; no inferred cue, source association, provider or dispatch.
The owner must keep the actual Map immutable under its own read isolation.
"""
from dataclasses import dataclass
from .canonical_map_admission import check_canonical_map_lease,lease_check_work
from .extraction import ExtractionBudget,GraphRequest
from .qualified_graph_batch import GraphBatchTask
from .component_k3_bound_batch import read_component_k3_batch
from .cognitive_types import RelationIntent,ObservedSufficientTask
from .cognitive_menu import ObservedFactorizedIntent,ObservedSourceAllocationIntent,GraphIntent,dispatch
from .path_read import read_path
from .proofs import Query,MAX_WORK as JOINT_MAX_WORK
from .law_catalog import CatalogPin,CatalogBudget,MAX_WORK
from .recursive_reasoning import RecursiveBudget
from .multi_root_joint_source_sensitivity import JointSourceBudget,certified_multi_root_joint_source_sensitivity

@dataclass(frozen=True)
class JointSourceTask:
    pin: CatalogPin
    laws: tuple
    queries: tuple[Query,...]
    scenarios: tuple[tuple[str,...],...]
    policy: str
    method: str
    recursive_budget: RecursiveBudget=RecursiveBudget()
    catalog_budget: CatalogBudget=CatalogBudget()
    source_budget: JointSourceBudget=JointSourceBudget()
    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
            or type(self.queries) is not tuple or type(self.scenarios) is not tuple
            or type(self.policy) is not str or self.policy not in
                ('observations_only','observations_and_declared_law_sources')
            or type(self.method) is not str or self.method not in
                ('reverse','scenario_reverse','scenario_forward','root_scalar')
            or type(self.recursive_budget) is not RecursiveBudget
            or type(self.catalog_budget) is not CatalogBudget
            or type(self.source_budget) is not JointSourceBudget):
            raise ValueError('explicit bounded current joint source scenario task required')

@dataclass(frozen=True,slots=True)
class StructuralRead:
    kind: str
    owner: str
    generation: str
    context: str
    scope_version: str
    status: str
    reason: str
    budget: int
    charged: int
    lease_verified: bool
    evidence: object|None
    # Properties cannot be changed by dataclass.replace. This report is never
    # a capability and its public fields are descriptive, not an issuance seal.
    @property
    def execution_permitted(self): return False
    @property
    def write_permitted(self): return False
    @property
    def source_authority(self): return False
    @property
    def hkb_support_qualified(self): return False
    @property
    def native_event(self): return False
    @property
    def physical_authority(self): return False


def read_structural(binding,world,lease,request,*,scope_version: str,budget: int,
                    extraction_budget: ExtractionBudget|None=None,
                    baseline: str|None=None) -> StructuralRead:
    """One explicit operation, inclusive of two canonical-lease checks.

    Graph mode requests BOTH maximum compatibility and k=3 hypothesis
    interval, fixed or seeded baseline specified by caller, never automatic.
    Path mode is the donor's strict observed-first directed read; inferred
    result remains conditional. Factorized mode exposes only independently
    checked finite observed assignments/counts. Joint source mode examines
    named exclusions, not actual deletion, independence or global cuts.

    The canonical lease is issued separately, paid explicitly by the owner.
    No prebuilt graph, digest assertion, caller truth flag, source-to-Page
    lookup, h rewrite or native clock/event enters this API.
    """
    if type(budget) is not int or not 0<=budget<=MAX_WORK:
        raise ValueError('explicit bounded total work cap required')
    kind=''
    if type(request) is GraphBatchTask:
        kind='maximum_compatibility_and_k3_interval'
        q=request.request
        owner,generation,context,actual_scope=q.owner,q.generation,q.context,q.expected_scope_version
        if type(extraction_budget) is not ExtractionBudget or type(baseline) is not str or baseline not in ('fixed','seeded'):
            raise ValueError('explicit fixed/seeded graph baseline and extraction cap required')
    elif type(request) is RelationIntent:
        kind='strict_directed_path'
        owner,generation,context,actual_scope=request.owner,request.generation,request.context,scope_version
        if request.mode!='strict_path' or type(request.query) is not Query or type(request.laws) is not tuple:
            raise ValueError('explicit strict typed path intent required')
    elif type(request) is ObservedSufficientTask:
        kind='observed_sufficient_else_conditional'
        p=request.pin
        owner,generation,context,actual_scope=p.owner,p.generation,p.context,p.scope_version
    elif type(request) in (ObservedFactorizedIntent,ObservedSourceAllocationIntent):
        kind='finite_observed_factorized_count' if type(request) is ObservedFactorizedIntent else 'finite_observed_source_label_'+request.objective
        p=request.task.pattern
        owner,generation,context,actual_scope=p.owner,p.generation,p.context,p.scope_version
    elif type(request) is GraphIntent:
        kind=request.purpose
        q=request.request
        if type(q) is not GraphRequest:raise ValueError('exact typed graph request required')
        owner,generation,context,actual_scope=q.owner,q.generation,q.context,q.expected_scope_version
    elif type(request) is JointSourceTask:
        if budget>JOINT_MAX_WORK:raise ValueError('joint-source total cap exceeds donor bound')
        kind='finite_joint_source_sensitivity'
        p=request.pin
        owner,generation,context,actual_scope=p.owner,p.generation,p.context,p.scope_version
    else:
        raise ValueError('exact typed structural request required')
    if kind!='maximum_compatibility_and_k3_interval' and (baseline is not None or extraction_budget is not None):
        raise ValueError('graph-only options cannot leak into other objective')
    if type(scope_version) is not str or actual_scope!=scope_version:
        raise ValueError('explicit matching scope version required')
    pins=dict(owner=owner,generation=generation,context=context,scope_version=scope_version)
    def finish(status,reason,charged=0,verified=False,evidence=None):
        if type(charged) is not int or not 0<=charged<=budget:
            raise AssertionError('read budget exceeded')
        return StructuralRead(kind,**pins,status=status,reason=reason,budget=budget,charged=charged,
                              lease_verified=verified,evidence=evidence)
    fee=lease_check_work(**pins)
    if budget<2*fee:return finish('deferred','lease_pre_and_final_reserve')
    before=check_canonical_map_lease(binding,world,lease,budget=fee,**pins)
    if not before.ok:return finish(before.status,before.reason,before.work_units)
    room=budget-2*fee
    if type(request) is GraphBatchTask:
        evidence=read_component_k3_batch(binding,world,request,extraction_budget=extraction_budget,
                                         total_budget=room,baseline=baseline)
        status,reason,spent=evidence.batch.status,evidence.batch.reason,evidence.batch.work
    elif type(request) is RelationIntent:
        evidence=read_path(world,owner=owner,context=context,query=request.query,laws=request.laws,
                           budget=room,audit_laws=request.audit_laws,independent_plan=True)
        status=evidence.result.status if evidence.result is not None else 'unqualified'
        reason,spent=evidence.stop,evidence.work_units
    elif type(request) in (ObservedFactorizedIntent,ObservedSourceAllocationIntent,ObservedSufficientTask,GraphIntent):
        evidence=dispatch(world,request,budget=room,hkb_binding=binding)
        status,reason,spent=evidence.status,evidence.reason,evidence.charged
    else:
        evidence=certified_multi_root_joint_source_sensitivity(binding,world,request.pin,
            request.queries,request.laws,scenarios=request.scenarios,policy=request.policy,
            method=request.method,total_work_units=room,budget=request.recursive_budget,
            catalog_budget=request.catalog_budget,source_budget=request.source_budget)
        status,reason,spent=evidence.status,evidence.reason,evidence.work
    if type(spent) is not int or not 0<=spent<=room:raise AssertionError('donor work cap exceeded')
    after=check_canonical_map_lease(binding,world,lease,budget=fee,**pins)
    charged=before.work_units+spent+after.work_units
    if not after.ok:return finish('refused','final_'+after.reason,charged)
    # The donor itself retains precise completeness and witness admission;
    # neither lease verification nor evidence existence imply semantic truth.
    return finish(status,reason,charged,True,evidence)
