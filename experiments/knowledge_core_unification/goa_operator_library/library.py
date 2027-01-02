"""One explicit opt-in GOA entry point over current structural/geometric facades.

No implicit mapping between the external HKB Map and native NKB page authority.
No automatic physical delivery, source promotion, learning or write.
"""
from dataclasses import dataclass,field
import math
from .intent import PartialIntent,qualify
from .precision import NumericBudget,adaptive_dot_rank,verify_dot_rank
from .transport import bounded_transport,verify_transport

MAX_STRUCTURAL_WORK=10_000_000
MAX_GEOMETRY_ROWS=4096
MAX_GEOMETRY_UNITS=100_000_000

@dataclass(frozen=True,slots=True)
class GeometryBudget:
    max_rows:int
    numeric_units:int
    max_transports:int=1
    def __post_init__(self):
        if type(self.max_rows)is not int or not 0<=self.max_rows<=MAX_GEOMETRY_ROWS or type(self.numeric_units)is not int or not 0<=self.numeric_units<=MAX_GEOMETRY_UNITS or type(self.max_transports)is not int or not 0<=self.max_transports<=1:
            raise ValueError("bounded geometry row, numeric and transport budgets")

@dataclass(frozen=True,slots=True)
class StructuralCall:
    semantic:str
    binding:object
    world:object
    lease:object
    intent:object
    owner:str
    generation:str
    context:str
    scope_version:str
    case_id:str
    budget:int
    extraction_budget:object=None
    baseline:str|None=None

@dataclass(frozen=True,slots=True)
class GeometryPin:
    scope:str
    context:str
    chart_id:str
    owner_revision:int
    owner_sha:str
    case_id:str

@dataclass(frozen=True,slots=True)
class GeometryRankCall:
    adapter:object
    snapshot:object
    query:object
    pin:GeometryPin
    budget:GeometryBudget
    weights:tuple=(1.,1.,1.)
    limit:int=4

@dataclass(frozen=True,slots=True)
class GeometryTransportCall:
    adapter:object
    snapshot:object
    pin:GeometryPin
    page_key:str
    path:object
    target_chart:object
    budget:GeometryBudget

@dataclass(frozen=True,slots=True)
class NumericDotCall:
    query:object
    keys:object
    identities:tuple[str,...]
    request_pin:str
    budget:NumericBudget
    mode:str="fp64"
    verification_budget:NumericBudget|None=None

@dataclass(frozen=True,slots=True)
class ConditionalTransportCall:
    rows:tuple
    query:object
    keys:object
    identities:tuple[str,...]
    request_pin:str
    budget:NumericBudget
    max_witnesses:int
    verification_budget:NumericBudget|None=None

@dataclass(frozen=True,slots=True)
class NativeReadCall:
    reader:object
    lease:object
    selected:tuple
    provider:object
    role_demand:object
    max_budget:int
    case_id:str
    coverage:float=1.

@dataclass(frozen=True,slots=True)
class QualifiedNativeReadCall:
    bridge:object
    lease:object
    selected:tuple
    packets:tuple
    provider:object
    role_demand:object
    max_budget:int
    case_id:str
    coverage:float=1.

@dataclass(frozen=True,slots=True)
class IndependentReadPair:
    structural:StructuralCall
    geometric:GeometryRankCall|GeometryTransportCall
    # No supported production cross-authority binding type yet.
    use_geometry_as_authoritative_identity:bool=False

@dataclass(frozen=True,slots=True)
class OperatorOutcome:
    semantic:str
    status:str
    reason:str
    payload:object=None
    work:tuple[tuple[str,int],...]=()
    children:tuple=()
    @property
    def execution_permitted(self):return False
    @property
    def write_permitted(self):return False
    @property
    def source_authority(self):return False
    @property
    def physical_authority(self):return False
    @property
    def hkb_support_qualified(self):return False

def _out(semantic,status,reason,payload=None,work=(),children=()):
    return OperatorOutcome(semantic,status,reason,payload,tuple(work),tuple(children))

def _text(x):return type(x)is str and bool(x) and len(x.encode("utf-8"))<=1024 and "\0" not in x

def _semantic(intent):
    # Lazy actual imports: no copied proof/graph solver and no native owner
    # initialized on import. Exact type gate prevents subclass intent aliasing.
    from ..goa_yellow.synarch_read_only import JointSourceTask
    from ..goa_yellow.qualified_graph_batch import GraphBatchTask
    from ..goa_yellow.cognitive_types import RelationIntent,ObservedSufficientTask
    from ..goa_yellow.cognitive_menu import ObservedFactorizedIntent,ObservedSourceAllocationIntent,GraphIntent
    if type(intent)is RelationIntent:
        if intent.mode!="strict_path":raise ValueError("explicit strict path only")
        return ("lookup"if not intent.laws else"path"),"strict_directed_path",(intent.owner,intent.generation,intent.context,None)
    if type(intent)is ObservedSufficientTask:
        p=intent.pin;return "observed_sufficient","observed_sufficient_else_conditional",(p.owner,p.generation,p.context,p.scope_version)
    if type(intent)is ObservedFactorizedIntent:
        t=intent.task;p=t.pattern
        # Output contract must be exact; don't mix blocks and selected purpose.
        if t.include_blocks and t.selected_assignments:raise ValueError("combined factor outputs need explicit donor call")
        semantic="all"if t.expand_all else"selected"if t.selected_assignments else"blocks"if t.include_blocks else"count"
        return semantic,"finite_observed_factorized_count",(p.owner,p.generation,p.context,p.scope_version)
    if type(intent)is ObservedSourceAllocationIntent:
        p=intent.task.pattern
        k="finite_observed_source_label_"+intent.objective
        return k,k,(p.owner,p.generation,p.context,p.scope_version)
    if type(intent)is GraphIntent:
        q=intent.request
        return intent.purpose,intent.purpose,(q.owner,q.generation,q.context,q.expected_scope_version)
    if type(intent)is GraphBatchTask:
        q=intent.request;return "graph_batch","maximum_compatibility_and_k3_interval",(q.owner,q.generation,q.context,q.expected_scope_version)
    if type(intent)is JointSourceTask:
        p=intent.pin;return "source_sensitivity","finite_joint_source_sensitivity",(p.owner,p.generation,p.context,p.scope_version)
    raise ValueError("unsupported exact typed intent")

def _validate_structural(c):
    if any(not _text(x)for x in (c.semantic,c.owner,c.generation,c.context,c.scope_version,c.case_id))or type(c.budget)is not int or not 0<=c.budget<=MAX_STRUCTURAL_WORK:raise ValueError("explicit current structural scope and bounded budget")
    semantic,kind,pins=_semantic(c.intent)
    if semantic!=c.semantic or pins[:3]!=(c.owner,c.generation,c.context)or pins[3] is not None and pins[3]!=c.scope_version:raise ValueError("wrong semantic or request binding")
    return kind

def _structural(c):
    from ..goa_yellow.synarch_read_only import read_structural,StructuralRead
    try:kind=_validate_structural(c)
    except (ValueError,TypeError,AttributeError):return _out(c.semantic,"refused","invalid_structural_request")
    # Actual current canonical lease is checked before/after by donor and
    # its cost charged. An issued lease isn't a native/physical capability.
    try:r=read_structural(c.binding,c.world,c.lease,c.intent,scope_version=c.scope_version,budget=c.budget,extraction_budget=c.extraction_budget,baseline=c.baseline)
    except (ValueError,TypeError,KeyError,AttributeError):return _out(c.semantic,"refused","structural_backend_refused",work=(("logical_units_reserved",c.budget),))
    if type(r)is not StructuralRead or (r.kind,r.owner,r.generation,r.context,r.scope_version,r.budget)!=(kind,c.owner,c.generation,c.context,c.scope_version,c.budget)or type(r.charged)is not int or not 0<=r.charged<=c.budget or r.execution_permitted or r.write_permitted or r.source_authority or r.hkb_support_qualified or r.physical_authority:
        return _out(c.semantic,"refused","invalid_structural_backend_receipt",work=(("logical_units",c.budget),))
    if not r.lease_verified:
        # Never pass stale/foreign evidence as a result.
        return _out(c.semantic,r.status,r.reason,work=(("logical_units",r.charged),))
    # Preserve donor epistemic type/status. A qualified count, conditional
    # proof, hypothesis or label-cut remains its own output contract.
    return _out(c.semantic,r.status,r.reason,r,(("logical_units",r.charged),))

def _geometry_validate(c):
    from ..goa_unified.orange_nkb_candidate import OrangeNKBGeometry,CandidateSnapshot
    if type(c.adapter)is not OrangeNKBGeometry or type(c.snapshot)is not CandidateSnapshot or type(c.pin)is not GeometryPin or type(c.budget)is not GeometryBudget:raise ValueError("exact current NKB geometry adapter/snapshot required")
    s=c.snapshot;p=c.pin
    if any(not _text(v)for v in (p.scope,p.context,p.chart_id,p.owner_sha,p.case_id))or type(p.owner_revision)is not int or p.owner_revision<0 or (s.scope,s.context,s.chart_id,s.owner_revision,s.owner_sha)!=(p.scope,p.context,p.chart_id,p.owner_revision,p.owner_sha)or s.authority or s.execution_permitted:raise ValueError("foreign geometry request binding")
    if len(s.pages)>c.budget.max_rows:raise OverflowError("candidate_row_cap")
    return s,p

def _rank(c):
    from ..goa_unified.orange_nkb_candidate import CandidateRanking,RankedCandidate
    semantic="rank"
    try:s,p=_geometry_validate(c)
    except OverflowError:return _out(semantic,"deferred","candidate_row_cap")
    except (ValueError,TypeError,AttributeError):return _out(semantic,"refused","invalid_geometry_request")
    n=len(s.pages)
    # Conservative declared numeric shape reservation, not actual arithmetic
    # instructions/energy. Actual adapter's owner fingerprint/currentness
    # checks are required but outside this numeric reservation.
    fee=64*(32+24*n)+n*max(1,n.bit_length())+8*n
    if fee>c.budget.numeric_units:return _out(semantic,"deferred","geometry_numeric_reservation")
    work=(("candidate_rows",n),("numeric_reserved",fee))
    try:r=c.adapter.rank(s,c.query,weights=c.weights,limit=c.limit)
    except (ValueError,TypeError,KeyError,AttributeError):return _out(semantic,"refused","geometry_backend_refused",work=work)
    if type(r)is not CandidateRanking or (r.scope,r.context,r.chart_id,r.owner_revision,r.owner_sha)!=(p.scope,p.context,p.chart_id,p.owner_revision,p.owner_sha)or r.query_sha!=c.query.fingerprint or r.status!="geometry_candidates_only"or r.authority or r.factual_match_verified or r.execution_permitted or len(r.candidates)!=min(n,c.limit)or type(r.weights)is not tuple or len(r.weights)!=3 or any(not math.isfinite(w)or w<=0 for w in r.weights)or not math.isclose(sum(r.weights),1.,rel_tol=1e-12,abs_tol=1e-14):
        return _out(semantic,"refused","invalid_geometry_backend_receipt",work=work)
    roster={v.key:v for v in s.pages};seen=set();prev=None
    for v in r.candidates:
        if type(v)is not RankedCandidate or v.page.key in seen or roster.get(v.page.key)!=v.page or len(v.squared_components)!=len(r.weights)or any(not math.isfinite(x)or x<0 for x in v.squared_components)or not math.isfinite(v.weighted_squared_distance):return _out(semantic,"refused","invalid_geometry_candidate_row",work=work)
        # Independent arithmetic consistency of reported component weights;
        # not independent geometry/source verification. Original donor order
        # remains candidate-only even if numerical ties exist.
        check=math.fsum(a*b for a,b in zip(v.squared_components,r.weights,strict=True))
        if not math.isclose(check,v.weighted_squared_distance,rel_tol=1e-12,abs_tol=1e-14):return _out(semantic,"refused","geometry_component_score_mismatch",work=work)
        key=(v.weighted_squared_distance,v.page.key)
        if prev is not None and key<prev:return _out(semantic,"refused","geometry_candidate_order_mismatch",work=work)
        prev=key;seen.add(v.page.key)
    return _out(semantic,r.status,"candidate_only_current_nkb_chart",r,work)

def _transport(c):
    from ..goa_unified.orange_nkb_candidate import TransportCandidate
    semantic="flat_transport"
    try:s,p=_geometry_validate(c)
    except OverflowError:return _out(semantic,"deferred","candidate_row_cap")
    except (ValueError,TypeError,AttributeError):return _out(semantic,"refused","invalid_geometry_request")
    fee=8*64*64+128
    if c.budget.max_transports<1 or fee>c.budget.numeric_units:return _out(semantic,"deferred","transport_numeric_reservation")
    work=(("candidate_rows",len(s.pages)),("numeric_reserved",fee),("transports",1))
    try:r=c.adapter.transport_flat(s,c.page_key,c.path,target_chart=c.target_chart)
    except (ValueError,TypeError,KeyError,AttributeError):return _out(semantic,"refused","transport_backend_refused",work=work)
    if type(r)is not TransportCandidate or (r.scope,r.context,r.start_chart,r.owner_revision,r.owner_sha)!=(p.scope,p.context,p.chart_id,p.owner_revision,p.owner_sha)or r.source.key!=c.page_key or r.source not in s.pages or r.status!="unqualified_flat_transport_candidate"or r.authority or r.execution_permitted:
        return _out(semantic,"refused","invalid_transport_backend_receipt",work=work)
    return _out(semantic,r.status,"candidate_only_role_local_flat_transport",r,work)

def _native(c):
    from ziwago.memory.native_goa_read import NativeGOARead,GOAReadReceipt,ProviderIdentity
    semantic="native_local_geometry"
    if type(c.reader)is not NativeGOARead or type(c.selected)is not tuple or not _text(c.case_id)or type(c.max_budget)is not int or c.max_budget<1 or type(c.coverage)not in (int,float)or not math.isfinite(c.coverage)or not 0<=c.coverage<=1:
        return _out(semantic,"refused","invalid_explicit_native_read")
    try:
        if type(c.provider.identity)is not ProviderIdentity:return _out(semantic,"refused","explicit_provider_identity_required")
        r=c.reader.read(c.lease,selected=c.selected,provider=c.provider,role_demand=c.role_demand,max_budget=c.max_budget,coverage=c.coverage)
        if type(r)is not GOAReadReceipt or not c.reader.current(r,lease=c.lease,selected=c.selected,provider=c.provider)or r.physical_delivery or r.execution_permitted or r.native_utility_qualified or r.factual_inference_permitted or type(r.request.budget)is not int or not 1<=r.request.budget<=c.max_budget:
            return _out(semantic,"refused","invalid_or_stale_native_read_receipt")
    except (ValueError,TypeError,KeyError,AttributeError,RuntimeError,IndexError):
        return _out(semantic,"refused","native_read_backend_refused",work=(("requested_native_budget",c.max_budget),))
    # This is selected ZAP candidate budget, NOT provider CPU/ATP metering.
    return _out(semantic,r.proposal.status,"current_local_page_candidate_only",r,(("requested_native_budget",c.max_budget),("selected_native_budget",r.request.budget)))

def _qualified_native(c):
    semantic="qualified_native_local_geometry"
    try:
        from ..goa_native_read.fact_crosswalk import QualifiedFactGOA,QualifiedGOAReadReceipt
        from ziwago.memory.native_goa_read import ProviderIdentity
    except ImportError:return _out(semantic,"refused","qualified_native_backend_unavailable")
    if type(c.bridge)is not QualifiedFactGOA or type(c.selected)is not tuple or type(c.packets)is not tuple or len(c.packets)!=3 or not _text(c.case_id)or type(c.max_budget)is not int or c.max_budget<1 or type(c.coverage)not in (int,float)or not math.isfinite(c.coverage)or not 0<=c.coverage<=1:
        return _out(semantic,"refused","explicit_qualified_native_binding_required")
    try:
        if type(c.provider.identity)is not ProviderIdentity:return _out(semantic,"refused","explicit_provider_identity_required")
        r=c.bridge.read(c.lease,selected=c.selected,packets=c.packets,provider=c.provider,role_demand=c.role_demand,max_budget=c.max_budget,coverage=c.coverage)
        if type(r)is not QualifiedGOAReadReceipt or not c.bridge.current(r,lease=c.lease,selected=c.selected,packets=c.packets,provider=c.provider)or r.physical_delivery or r.execution_permitted or r.native_utility_qualified or r.factual_inference_permitted or type(r.candidate.request.budget)is not int or not 1<=r.candidate.request.budget<=c.max_budget:
            return _out(semantic,"refused","invalid_or_stale_qualified_native_receipt")
    except (ValueError,TypeError,KeyError,AttributeError,RuntimeError,IndexError):
        return _out(semantic,"refused","qualified_native_backend_refused",work=(("requested_native_budget",c.max_budget),))
    return _out(semantic,r.candidate.proposal.status,"explicit_current_source_page_crosswalk_candidate_only",r,(("requested_native_budget",c.max_budget),("selected_native_budget",r.candidate.request.budget)))

def dispatch(call)->OperatorOutcome:
    """Single explicit entry point. No cross-source authorization shortcut."""
    if type(call)is PartialIntent:
        r=qualify(call);return _out("intent_qualification",r.status,r.reason,r,(("structural_comparisons",r.comparisons),))
    if type(call)is StructuralCall:return _structural(call)
    if type(call)is GeometryRankCall:return _rank(call)
    if type(call)is GeometryTransportCall:return _transport(call)
    if type(call)is NativeReadCall:return _native(call)
    if type(call)is QualifiedNativeReadCall:return _qualified_native(call)
    if type(call)is NumericDotCall:
        try:r=adaptive_dot_rank(call.query,call.keys,call.identities,request_pin=call.request_pin,budget=call.budget,mode=call.mode)
        except (ValueError,TypeError,OverflowError):return _out("numeric_dot","refused","invalid_numeric_request")
        work=[("numeric_units",r.work)]
        if call.verification_budget is not None:
            v=verify_dot_rank(call.query,call.keys,call.identities,r,request_pin=call.request_pin,budget=call.verification_budget);work.append(("verification_units",v.work))
            if not v.ok:return _out("numeric_dot","unqualified",v.reason,work=work)
        return _out("numeric_dot",r.status,"numeric_only",r,work)
    if type(call)is ConditionalTransportCall:
        try:r=bounded_transport(call.rows,call.query,call.keys,call.identities,request_pin=call.request_pin,budget=call.budget,max_witnesses=call.max_witnesses)
        except (ValueError,TypeError,OverflowError):return _out("conditional_transport","refused","invalid_conditional_transport_request")
        work=[("numeric_units",r.work)]
        if call.verification_budget is not None and r.intervals:
            ok,fee=verify_transport(call.rows,call.query,call.keys,call.identities,r,request_pin=call.request_pin,budget=call.verification_budget);work.append(("verification_units",fee))
            if not ok:return _out("conditional_transport","unqualified","conditional_numeric_witness_refused",work=work)
        return _out("conditional_transport",r.status,"conditional_model_only",r,work)
    if type(call)is IndependentReadPair:
        if type(call.use_geometry_as_authoritative_identity)is not bool or call.use_geometry_as_authoritative_identity:
            return _out("independent_read_pair","refused","no_verified_cross_authority_binding")
        if type(call.structural)is not StructuralCall or type(call.geometric) not in (GeometryRankCall,GeometryTransportCall):
            return _out("independent_read_pair","refused","explicit_separate_current_calls_required")
        # No merge of identities, no geometry-as-fact, no extra native task.
        x=dispatch(call.structural);y=dispatch(call.geometric)
        return _out("independent_read_pair","separate_results_only","distinct_source_authorities_no_crosswalk",children=(x,y))
    # Optional learned operators are separate explicit calls. Runtime may
    # omit this module; no default or fallback to another semantic purpose.
    try:
        from .learned_operator import LearnedScoreCall,UtilityCall,Score,BudgetDecision,dispatch_learned
    except ImportError:return _out("unknown","refused","explicit_operator_call_required")
    if type(call)is LearnedScoreCall:
        if type(call.budget)is not int or call.budget<0:return _out("learned_candidate_score","refused","invalid_budget")
        try:r=dispatch_learned(call)
        except (ValueError,TypeError,AttributeError,OverflowError):return _out("learned_candidate_score","refused","learned_backend_refused")
        if type(r)is not Score or r.execution_permitted or r.authority_write_permitted or type(r.numeric_reserved)is not int or not 0<=r.numeric_reserved<=call.budget:
            return _out("learned_candidate_score","refused","invalid_learned_score_receipt")
        return _out("learned_candidate_score",r.status,r.reason,r,(("numeric_reserved",r.numeric_reserved),))
    if type(call)is UtilityCall:
        if type(call.budget)is not int or call.budget<0:return _out("adaptive_utility","refused","invalid_budget")
        try:r=dispatch_learned(call)
        except (ValueError,TypeError,AttributeError,OverflowError):return _out("adaptive_utility","refused","utility_backend_refused")
        if type(r)is not BudgetDecision or r.execution_permitted or r.authority_write_permitted or type(r.extra)is not int or not 0<=r.extra<=call.budget:
            return _out("adaptive_utility","refused","invalid_utility_receipt")
        return _out("adaptive_utility",r.status,r.reason,r,(("optional_extra_units",r.extra),))
    return _out("unknown","refused","explicit_operator_call_required")
