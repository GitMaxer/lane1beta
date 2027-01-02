"""GY04 explicit cognitive operator menu (detached, read-only).

The declared task intent decides the admissible *kind* of result. No learned
router may turn a relaxed cohesion hypothesis into a fact or a native action.
HKB remains the only facts/typed-lifetime authority. Navigation is an optional
existing 64D owner batch, not a second geometry. All graph work is query-local.
"""
from dataclasses import dataclass, replace
from .resource_math import resource_cap
from .cognitive_types import (ResourceHint, RelationIntent, ObservationIntent, GraphWork, CognitiveResult,
                              ObservedSufficientTask, OBSERVED_SUFFICIENT_OBJECTIVE)
from .fast_menu import _dispatch_current_explicit
from .extraction import (ExtractionBudget, GraphRequest, NavigationBatch,
                         extract_view, verify_current_view, StaleSnapshot)
from .fact_compatibility import fact_graph
from .grouped_fact_masks import grouped_fact_graph, verify_group_certificate
from .view_representation_selector import select_verified_view_representation
from .anytime_cover import audited_cover_escrow
from .incremental_interval import IncrementalIntervalSearch
from .qualified_catalog_read import read_qualified_catalog
from .law_catalog import CatalogPin, LawCatalog, LawSelection
from .recursive_reasoning import certified_recursive_read
from .linear_recursive import certified_linear_read
from .regular_recursive import certified_regular_read
from .left_regular import certified_left_regular_read
from .recursive_portfolio import recursive_portfolio_read
from .qualified_right_continuation import read_right_staged
from .nested_evidence_obligations import plan_nested_evidence
from .nested_evidence_schedule import EvidenceTarget,schedule_nested_evidence
from .repair_reasoning import certified_repair_analysis
from .repair_perspective import PerspectiveHypothesis,certified_perspective
from .qualified_repair_questions import read_repair_questions
from .navigation_screen import read_screened_navigation
from .observed_conjunctive import PatternIntent,PatternBudget,read_observed_patterns
from .observed_factorized import FactorizedIntent,FactorizedBudget,read_factorized_patterns
from .observed_treewidth import TreewidthIntent,TreewidthBudget,read_treewidth_count
from .observed_cutset import CutsetIntent,CutsetBudget,read_cutset_count
from .observed_distinct_sources import DistinctSourceIntent,DistinctSourceResult,qualify_distinct_sources
from .observed_source_capacity import SourceCapacityResult,qualify_source_capacity
from .observed_source_stability import SourceStabilityResult,qualify_source_stability
from .observed_source_resilience import SourceResilienceResult,SourceDeletionWitness,qualify_source_resilience
from .logical_orchestration import LogicalTask,orchestrate
from .samecall_logical_reuse import orchestrate_reused
from .logical_alternatives import LogicalAlternativeTask,read_logical_alternatives,POLICIES
from .shared_logical_alternatives import read_shared_logical_alternatives,SHARED_POLICIES
from .direct_relaxed_interval import qualified_direct_interval
from .relaxed_cover_interval import qualified_relaxed_interval
from .hard_relaxed_cover import qualified_hard_interval
from .disjoint_hard_cover import qualified_disjoint_interval
from .focus_topk import qualified_focus_topk,MODES as FOCUS_MODES
from .source_set_topk import qualified_source_set_topk,MODES as SOURCE_SET_MODES
from .navigation_multirole import MultiRoleNavigationIntent,MultiRoleBudget,read_multirole_navigation
from .nested_source_cuts import CutBudget,minimal_source_cuts
from .recursive_source_cuts import RecursiveSourceBudget,recursive_source_cuts
from .context_comparison import ContextComparisonIntent,ContextComparisonBudget,read_context_comparison
from .context_comparison_groups import ContextPairRequest,read_context_comparison_groups,read_context_requested_pairs
from .evidence_source_sequence import EvidenceOffer,plan_evidence_sequence
from .clarification_depth_sequence import DepthOffer,clarify_depth_sequence
from .hypothesis_refinement import RefinementBudget,Refinement,refine
from .navigation_clarification import AuthorizedQuestion,ClarificationBudget,clarify_navigation
from .maximal_first_check_gate import guarded_maximal_compatibility_witnesses
from .maximal_topology import maximal_compatibility_witnesses
from .nested_source_batch import SourceExclusionRequest,qualify_nested_source_batch
from .qualified_hybrid_interval import read_hybrid_interval
from .qualified_source_read import read_qualified_sources
from .qualified_fact_read import read_qualified_fact
from .fact_dispatch import FactOnlyQuery
from .source_diversity import source_diverse_witness, COMPATIBILITY_CONTRACT
from .proposition_diversity import proposition_diverse_witness, CONTRACT as PROPOSITION_CONTRACT
from .cardinality_topology import cardinality_compatibility_witness
from .large_cardinality_admission import LargeCardinalityIntent, read_large_cardinality, PURPOSE as LARGE_CARDINALITY_PURPOSE
from .operators import (max_clique, maximal_cliques, max_kplex, max_quasiclique,
                        verify_search_result, verify_enumeration_result)
from .hybrid_clique import hybrid_max_clique, verify_hybrid_result
from .root_certificate import root_certificate_max_clique, verify_root_certificate
from .component_clique import component_maximal_cliques, verify_component_enumeration
from .relaxed_core import relaxed_core_max, verify_relaxed_core
from .path_read import read_path
from .navigation_read import NavigationIntent, read_navigation
from .proofs import Query
from .hkb_direct import HKBReadBinding, DirectBudget, direct_hkb_read, _binding_current
from .support_read import read_support
from .obligation_read import read_obligations
from .budget_audit import (worst_case_audit_reserve, audit_search_result, audit_hybrid_result,
                           audit_relaxed_core, audit_enumeration_result,
                           audit_component_enumeration, audit_root_certificate)


@dataclass(frozen=True)
class NestedIntent:
    """Explicit caller-complete declared catalog, not global HKB registry."""
    pin: CatalogPin
    catalog: LawCatalog
    laws: tuple
    query: Query
    shared_prefix: bool=False
    qualification: str='exact_replay'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.catalog) is not LawCatalog
                or type(self.laws) is not tuple or not isinstance(self.query,Query)
                or self.query.object is not None or type(self.shared_prefix) is not bool
                or self.qualification not in ('exact_replay','semantic_closure','semantic_trie')):
            raise ValueError('exact issued catalog and open typed query required')


@dataclass(frozen=True)
class RecursiveIntent:
    """Explicit positive recursive set-valued declaration semantics."""
    pin: CatalogPin
    laws: tuple
    query: Query
    operator:str='delta'

    def __post_init__(self):
        if type(self.pin) is not CatalogPin or type(self.laws) is not tuple or not isinstance(self.query,Query) or self.query.object is not None or self.operator not in ('delta','linear_specialized','regular_right','regular_right_shared_prefix','regular_left','regular_left_global','static_portfolio','transitive_copy_scc','transitive_copy_cone'):
            raise ValueError('exact full caller declaration pin and open query required')
        if self.operator in ('transitive_copy_scc','transitive_copy_cone') and (type(self.operator) is not str or type(self.query) is not Query):
            raise ValueError('exact typed explicit nonlinear copy operator required')


@dataclass(frozen=True)
class RecursiveMultiRootIntent:
    """Explicit current same-scope typed right-regular root batch.

    Independent root identities/proofs; shared actual current local reads,
    never a global knowledge graph or candidate identity assertion.
    """
    pin: CatalogPin
    laws: tuple
    queries: tuple[Query,...]
    method: str

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
                or type(self.queries) is not tuple or not 1<=len(self.queries)<=128
                or not all(type(q) is Query and q.object is None and all(type(x) is str and 0<len(x)<=256 and x.strip() and '\x00' not in x for x in (q.subject,q.predicate)) for q in self.queries)
                or len({q.subject for q in self.queries})!=len(self.queries)
                or len({q.predicate for q in self.queries})!=1
                or type(self.method) is not str or self.method not in ('packed','scalar')):
            raise ValueError('explicit bounded distinct current same-role root queries required')


@dataclass(frozen=True)
class RecursiveSourceSensitivityIntent:
    """Explicit finite single-label exclusion sensitivity, not HKB facts.

    One same-current root catalog, exact finite observation labels, explicit
    policy and algorithm. No source independence, deletion or native use.
    """
    pin: CatalogPin
    laws: tuple
    queries: tuple[Query,...]
    labels: tuple[str,...]
    policy: str
    method: str

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
                or type(self.queries) is not tuple or not 1<=len(self.queries)<=128
                or not all(type(q) is Query and q.object is None and all(type(x) is str and 0<len(x)<=256 and x.strip() and '\x00' not in x for x in (q.subject,q.predicate)) for q in self.queries)
                or len({q.subject for q in self.queries})!=len(self.queries)
                or len({q.predicate for q in self.queries})!=1
                or type(self.labels) is not tuple or not 1<=len(self.labels)<=64
                or not all(type(x) is str and 0<len(x)<=256 and x.strip() and '\x00' not in x for x in self.labels)
                or len(set(self.labels))!=len(self.labels)
                or type(self.policy) is not str or self.policy not in ('observations_only','observations_and_declared_law_sources')
                or type(self.method) is not str or self.method not in ('reverse','scenario_reverse','scenario_forward','root_scalar')):
            raise ValueError('explicit bounded current root and single-source-label scenarios required')


@dataclass(frozen=True)
class RecursiveWhyNotIntent:
    """Explicit current right-regular unknown-slot diagnosis.

    target=None requests the open-query unknown status; a named target must
    be a known entity of the current role target type. Bare census is the
    cheaper default; cause attribution requires an explicit mode.
    """
    pin: CatalogPin
    laws: tuple
    query: Query
    target: str|None
    mode: str='empty_census'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
                or type(self.query) is not Query or self.query.object is not None
                or self.target is not None and type(self.target) is not str
                or type(self.mode) is not str or self.mode not in ('empty_census','attributed','attributed_shared')):
            raise ValueError('explicit bounded current right-regular why-not request required')


@dataclass(frozen=True)
class RecursiveHypotheticalIntent:
    """Explicit finite typed proposal completion, never existing HKB fact.

    Caller chooses a known typed target and a finite proposal universe,
    explicitly acknowledges that universe, and chooses an exact method.
    No proposal, source group, default policy or native transport is inferred.
    """
    pin: CatalogPin
    laws: tuple
    query: Query
    target: str
    proposals: tuple
    declared_universe: bool
    method: str

    def __post_init__(self):
        from .regular_hypothetical import Proposal
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
                or type(self.query) is not Query or self.query.object is not None
                or type(self.target) is not str or not self.target.strip() or len(self.target)>256
                or type(self.proposals) is not tuple or len(self.proposals)>64
                or not all(type(p) is Proposal for p in self.proposals)
                or type(self.declared_universe) is not bool
                or type(self.method) is not str or self.method not in ('symbolic','exhaustive','branch')):
            raise ValueError('explicit bounded finite hypothetical proposal query required')


@dataclass(frozen=True)
class RecursiveHypotheticalConflictIntent:
    """Explicit finite overlay incompatibility, or joint conflict/completion.

    This is not a request for a negative fact, global consistency verdict,
    actual proof, or native execution. Both mode and method are explicit.
    """
    pin: CatalogPin
    laws: tuple
    query: Query
    target: str
    proposals: tuple
    declared_universe: bool
    mode: str
    method: str

    def __post_init__(self):
        from .regular_hypothetical import Proposal
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
                or type(self.query) is not Query or self.query.object is not None
                or type(self.target) is not str or not self.target.strip() or len(self.target)>256
                or type(self.proposals) is not tuple or len(self.proposals)>64
                or not all(type(p) is Proposal for p in self.proposals)
                or type(self.declared_universe) is not bool
                or type(self.mode) is not str or type(self.method) is not str
                or not ((self.mode=='conflicts' and self.method in ('symbolic','exhaustive','branch','projected','structural_branch'))
                        or (self.mode=='joint' and self.method in ('pruned','separate','separate_branch')))):
            raise ValueError('explicit bounded finite hypothetical conflict diagnostic required')


@dataclass(frozen=True)
class RecursiveGoalOverlayIntent:
    """Explicit finite multi-goal singleton / named distinct-slot pair menu.

    Membership is exact only under caller proposals, not observations. Witness
    mode explicitly adds hypothetical paths; neither is actual HKB support,
    proof of impossibility, full minimal family, or native execution.
    """
    pin: CatalogPin
    laws: tuple
    query: Query
    targets: tuple[str,...]
    proposals: tuple
    pairs: tuple[tuple[str,str],...]
    declared_universe: bool
    method: str
    evidence: str

    def __post_init__(self):
        from .regular_hypothetical import Proposal
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
                or type(self.query) is not Query or self.query.object is not None
                or type(self.targets) is not tuple or not 1<=len(self.targets)<=32
                or not all(type(t) is str and 0<len(t)<=256 and t.strip() and '\x00' not in t for t in self.targets)
                or len(set(self.targets))!=len(self.targets)
                or type(self.proposals) is not tuple or len(self.proposals)>64
                or not all(type(p) is Proposal for p in self.proposals)
                or type(self.pairs) is not tuple or len(self.pairs)>1984
                or not all(type(p) is tuple and len(p)==2 and all(type(x) is str and 0<len(x)<=256 and x.strip() and '\x00' not in x for x in p) for p in self.pairs)
                or type(self.declared_universe) is not bool
                or type(self.method) is not str or self.method not in ('literal','packed','packed_reverse')
                or type(self.evidence) is not str or self.evidence not in ('membership','witness')):
            raise ValueError('explicit bounded finite multi-goal hypothetical overlay required')


@dataclass(frozen=True)
class NestedSourceIntent:
    """Conditional source-group exclusion diagnostic, not empirical support."""
    pin: CatalogPin
    catalog: LawCatalog
    laws: tuple
    query: Query
    exclusions: tuple=()
    pairwise_distinct_leaves: bool=False
    operator:str='shared_masks'
    qualification:str='external_replay'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.catalog) is not LawCatalog
                or type(self.laws) is not tuple or not isinstance(self.query,Query)
                or self.query.object is not None or type(self.exclusions) is not tuple
                or type(self.pairwise_distinct_leaves) is not bool
                or self.operator not in ('shared_masks','fixed_fit_masks','auto')
                or self.qualification not in ('external_replay','fused_once')
                or self.operator=='auto' and self.qualification!='fused_once'):
            raise ValueError('exact caller-catalog source diagnostic intent required')


@dataclass(frozen=True)
class LogicalReuseIntent:
    """Explicit same-call declaration authorization reuse; final proof unchanged."""
    task:LogicalTask

    def __post_init__(self):
        if type(self.task) is not LogicalTask:
            raise ValueError('explicit current logical task required')


@dataclass(frozen=True)
class LogicalAlternativesIntent:
    """Read each member of an independently complete external candidate set."""
    task:LogicalAlternativeTask
    policy:str='sequential'

    def __post_init__(self):
        if type(self.task) is not LogicalAlternativeTask or self.policy not in (*POLICIES,*SHARED_POLICIES):
            raise ValueError('explicit selected-batch logical intent required')


@dataclass(frozen=True)
class ClarificationSequenceIntent:
    """Explicit intermediate depth offers, one current immutable menu."""
    navigation_intent:NavigationIntent
    menu:tuple
    offers:tuple
    limits:ClarificationBudget=ClarificationBudget()

    def __post_init__(self):
        if (type(self.navigation_intent) is not NavigationIntent or type(self.menu) is not tuple
                or type(self.limits) is not ClarificationBudget or len(self.menu)>self.limits.max_questions
                or any(type(q) is not AuthorizedQuestion for q in self.menu) or len(set(self.menu))!=len(self.menu)
                or type(self.offers) is not tuple or not 1<=len(self.offers)<=6
                or any(type(x) is not DepthOffer or x.depth>self.limits.max_depth for x in self.offers)
                or any(a.depth>b.depth for a,b in zip(self.offers,self.offers[1:]))):
            raise ValueError('explicit authorized menu and nondecreasing bounded depth offers required')


@dataclass(frozen=True)
class HypothesisRefinementIntent:
    """Current competing direct path declarations, prior only an ordering hint."""
    pin:CatalogPin
    laws:tuple
    selection:LawSelection
    query:Query
    method:str='greedy'
    prior:Refinement|None=None
    limits:RefinementBudget=RefinementBudget()

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
                or type(self.selection) is not LawSelection or type(self.query) is not Query
                or self.query.object is not None or type(self.limits) is not RefinementBudget
                or self.method not in ('restart','greedy','static_cost','prior_cost','prior_impact','prior_impact_light')
                or self.prior is not None and type(self.prior) is not Refinement):
            raise ValueError('bounded current competing direct path task required')


@dataclass(frozen=True)
class MultiRoleReadIntent:
    """One exact selected candidate batch, explicit separate observed roles."""
    task:MultiRoleNavigationIntent
    method:str='union'
    limits:MultiRoleBudget=MultiRoleBudget()

    def __post_init__(self):
        if type(self.task) is not MultiRoleNavigationIntent or type(self.limits) is not MultiRoleBudget or self.method not in ('union','per_role'):
            raise ValueError('explicit bounded multi-role current read required')


@dataclass(frozen=True)
class ContextReadIntent:
    """Explicit named subjects and independently pinned scopes; no merge."""
    task:ContextComparisonIntent
    mode:str='full_pairs'
    method:str='scope_union'
    limits:ContextComparisonBudget=ContextComparisonBudget()
    pair_requests:tuple|None=None
    expand_all:bool=False

    def __post_init__(self):
        if (type(self.task) is not ContextComparisonIntent or type(self.limits) is not ContextComparisonBudget
                or self.mode not in ('full_pairs','groups','requested_pairs')
                or self.method not in ('scope_union','scope_union_reserved','role_batch','per_slot')
                or type(self.expand_all) is not bool
                or self.pair_requests is not None and (type(self.pair_requests) is not tuple
                    or any(type(x) is not ContextPairRequest for x in self.pair_requests))
                or self.mode=='full_pairs' and (self.pair_requests is not None or self.expand_all)
                or self.mode=='requested_pairs' and self.pair_requests is None and not self.expand_all
                or self.expand_all and self.pair_requests is not None):
            raise ValueError('explicit bounded current context comparison output required')


@dataclass(frozen=True)
class RecursiveSourceCutsIntent:
    """Bounded diagnostic exclusion of current positively grounded recursive support."""
    pin:CatalogPin
    laws:tuple
    query:Query
    target:str
    exclusions:tuple=()
    protected_groups:tuple=()
    head_group:str|None=None
    pairwise:bool=False
    limits:CutBudget=CutBudget()
    source_limits:RecursiveSourceBudget=RecursiveSourceBudget()
    method:str='symbolic'
    linear_mode:str='none'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple or type(self.query) is not Query
                or self.query.object is not None or type(self.target) is not str or not self.target
                or type(self.exclusions) is not tuple or type(self.protected_groups) is not tuple
                or self.head_group is not None and (type(self.head_group) is not str or not self.head_group)
                or type(self.pairwise) is not bool or type(self.limits) is not CutBudget
                or type(self.source_limits) is not RecursiveSourceBudget
                or self.method not in ('symbolic','exhaustive','implicit') or self.linear_mode not in ('none','auto')):
            raise ValueError('explicit bounded positive recursive source-cut diagnostic required')


@dataclass(frozen=True)
class SourceCutsIntent:
    """Minimal diagnostic exclusions, not deletion or source reliability."""
    pin:CatalogPin
    catalog:LawCatalog
    laws:tuple
    query:Query
    target:str
    exclusions:tuple=()
    protected_groups:tuple=()
    head_group:str|None=None
    pairwise_distinct_leaves:bool=False
    limits:CutBudget=CutBudget()
    method:str='symbolic'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.catalog) is not LawCatalog or type(self.laws) is not tuple
                or type(self.query) is not Query or self.query.object is not None or type(self.target) is not str or not self.target
                or type(self.exclusions) is not tuple or type(self.protected_groups) is not tuple
                or self.head_group is not None and (type(self.head_group) is not str or not self.head_group)
                or type(self.pairwise_distinct_leaves) is not bool or type(self.limits) is not CutBudget
                or self.method not in ('symbolic','exhaustive')):
            raise ValueError('bounded current source-cut diagnostic required')


@dataclass(frozen=True)
class EvidenceSequenceIntent:
    """Caller requests intermediate source diagnostics/frontier stages."""
    pin:CatalogPin
    laws:tuple
    query:Query
    offers:tuple
    exclusions:tuple=()
    pairwise_distinct_leaves:bool=False
    mode:str='projected_shared_frontier'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple or type(self.query) is not Query
                or self.query.object is not None or type(self.offers) is not tuple or not 1<=len(self.offers)<=8
                or any(type(x) is not EvidenceOffer for x in self.offers) or type(self.exclusions) is not tuple
                or type(self.pairwise_distinct_leaves) is not bool
                or self.mode not in ('shared_frontier','repeated_frontier','projected_shared_frontier','projected_repeated_frontier')
                or self.pairwise_distinct_leaves and self.mode.startswith('projected')):
            raise ValueError('explicit bounded current evidence stage sequence required')


@dataclass(frozen=True)
class FocusSourceTopKIntent:
    """Distinct (object, exact source-label set) structural alternatives."""
    request:GraphRequest
    focus:tuple
    top_k:int=5
    method:str='topology_heap'

    def __post_init__(self):
        if (type(self.request) is not GraphRequest or type(self.focus) is not tuple or len(self.focus)!=2
                or any(type(x) is not str or not x for x in self.focus)
                or self.focus[0] not in self.request.subjects or self.focus[1] not in self.request.roles
                or type(self.top_k) is not int or not 1<=self.top_k<=16 or self.method not in SOURCE_SET_MODES):
            raise ValueError('explicit current focused conflict and source-set rank required')


@dataclass(frozen=True)
class FocusTopKIntent:
    """Distinct object alternatives in an explicit current functional conflict."""
    request:GraphRequest
    focus:tuple
    top_k:int=3
    method:str='topology'

    def __post_init__(self):
        if (type(self.request) is not GraphRequest or type(self.focus) is not tuple or len(self.focus)!=2
                or any(type(x) is not str or not x for x in self.focus)
                or self.focus[0] not in self.request.subjects or self.focus[1] not in self.request.roles
                or type(self.top_k) is not int or not 1<=self.top_k<=16 or self.method not in FOCUS_MODES):
            raise ValueError('explicit current focused conflict and bounded rank needed')


@dataclass(frozen=True)
class ClarificationIntent:
    """Only caller-authorized questions, no external action or identity."""
    navigation_intent:NavigationIntent
    menu:tuple
    limits:ClarificationBudget=ClarificationBudget()
    method:str='bounded_exact'

    def __post_init__(self):
        if (type(self.navigation_intent) is not NavigationIntent or type(self.menu) is not tuple
                or type(self.limits) is not ClarificationBudget or len(self.menu)>self.limits.max_questions
                or any(type(q) is not AuthorizedQuestion for q in self.menu)
                or len(set(self.menu))!=len(self.menu)
                or self.method not in ('exact','bounded_exact','greedy','role_order')):
            raise ValueError('explicit bounded authorized clarification intent required')


@dataclass(frozen=True)
class ScreenedNavigationIntent:
    """Optional independent complete candidate-set replay and exact fallback."""
    navigation_intent:NavigationIntent
    method:str='adaptive_spread'

    def __post_init__(self):
        if type(self.navigation_intent) is not NavigationIntent or self.method not in ('screened','adaptive','adaptive_spread','exact','exact_sparse'):
            raise ValueError('explicit screened navigation intent required')


@dataclass(frozen=True)
class ObservedSourceAllocationIntent:
    """Explicit selected observed tuple and distinct source-label objective."""
    task:DistinctSourceIntent
    objective:str
    method:str
    limits:PatternBudget=PatternBudget()

    def __post_init__(self):
        if (type(self.task) is not DistinctSourceIntent or type(self.limits) is not PatternBudget or
                type(self.objective) is not str or type(self.method) is not str or
                self.objective not in ('distinct','capacity','stability','resilience') or
                self.objective=='distinct' and self.method not in ('augment','augment_free_first') or
                self.objective=='capacity' and self.method not in ('kuhn','kuhn_free_first') or
                self.objective=='stability' and self.method!='alternating' or
                self.objective=='resilience' and self.method not in ('subset_bitset','subset_incidence')):
            raise ValueError('explicit selected observed source-label objective/method required')


@dataclass(frozen=True)
class ObservedCutsetCountIntent:
    """Explicit named cutset/residual order and complete conditioned count."""
    task:CutsetIntent
    method:str
    limits:CutsetBudget=CutsetBudget()
    slot_intake:str='generic'

    def __post_init__(self):
        if type(self.slot_intake) is not str or self.slot_intake not in ('generic','compact_depth_one'):
            raise ValueError('explicit finite slot intake mode required')
        if type(self.task) is not CutsetIntent or type(self.limits) is not CutsetBudget or type(self.method) is not str or self.method not in ('condition_bucket','condition_stream','condition_grouped'):
            raise ValueError('explicit finite conditioned observed count method required')


@dataclass(frozen=True)
class ObservedTreewidthCountIntent:
    """Explicit named finite count with caller order, no automatic planner."""
    task:TreewidthIntent
    method:str='bucket'
    limits:TreewidthBudget=TreewidthBudget()
    slot_intake:str='generic'

    def __post_init__(self):
        if type(self.slot_intake) is not str or self.slot_intake not in ('generic','compact_depth_one'):
            raise ValueError('explicit finite slot intake mode required')
        if (type(self.task) is not TreewidthIntent or type(self.limits) is not TreewidthBudget
                or type(self.method) is not str or self.method not in ('bucket','stream_hash')
                or self.method=='stream_hash' and self.task.include_tables):
            raise ValueError('explicit finite observed width-two count/order required')


@dataclass(frozen=True)
class ObservedFactorizedIntent:
    """Explicit finite observed count/blocks, not a ranked/proof result."""
    task:FactorizedIntent
    method:str='separator'
    qualification:str='full_cartesian'
    limits:FactorizedBudget=FactorizedBudget()
    slot_intake:str='generic'

    def __post_init__(self):
        if type(self.slot_intake) is not str or self.slot_intake not in ('generic','compact_depth_one'):
            raise ValueError('explicit finite slot intake mode required')
        if (type(self.task) is not FactorizedIntent or type(self.limits) is not FactorizedBudget
                or type(self.method) is not str or self.method not in ('separator','separator_adaptive','enumerate','enumerate_independent')
                or type(self.qualification) is not str or self.qualification not in ('full_cartesian','support_keys')
                or self.method=='enumerate_independent' and (self.task.include_blocks or self.qualification!='full_cartesian')):
            raise ValueError('explicit finite observed count/factor blocks and exact qualification required')


@dataclass(frozen=True)
class ObservedConjunctiveIntent:
    """Explicit named finite typed observed compatibility; never a proof."""
    task:PatternIntent
    method:str='hash'
    limits:PatternBudget=PatternBudget()

    def __post_init__(self):
        if type(self.task) is not PatternIntent or type(self.method) is not str or self.method not in ('hash','hash_mrv') or type(self.limits) is not PatternBudget:
            raise ValueError('explicit finite observed conjunctive intent required')


@dataclass(frozen=True)
class CompleteGeometryGateIntent:
    """Explicit gate only: no ranked partial alternatives or typed slot read."""
    task:MultiRoleNavigationIntent
    method:str='early'
    role_partition:bool=True

    def __post_init__(self):
        if (type(self.task) is not MultiRoleNavigationIntent or self.method not in ('early','early_sparse')
                or type(self.role_partition) is not bool
                or not self.task.request.expected_scope_version
                or any(c.source_group is not None or c.object is not None for c in self.task.constraints)):
            raise ValueError('explicit current scope and geometry-only complete batch, no source or object filters required')


@dataclass(frozen=True)
class PerspectiveIntent:
    """Explicit hypothesis over current named slots/source requirements only."""
    pin: CatalogPin
    laws: tuple
    query: Query
    hypothesis: PerspectiveHypothesis

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
            or not isinstance(self.query,Query) or self.query.object is not None
            or type(self.hypothesis) is not PerspectiveHypothesis or self.hypothesis.pin!=self.pin):
            raise ValueError('exact explicit current perspective hypothesis required')


@dataclass(frozen=True)
class RepairQuestionIntent:
    """Explicit local ambiguity-disambiguation plan, not an actual answer."""
    pin: CatalogPin
    laws: tuple
    query: Query
    max_questions:int=2
    hypothesis:PerspectiveHypothesis|None=None
    method:str='exact_capacity'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple or not isinstance(self.query,Query)
            or self.query.object is not None or type(self.max_questions) is not int or not 0<=self.max_questions<=4
            or self.method not in ('exact','exact_capacity','greedy_minimax','greedy_information','slot_degree')
            or self.hypothesis is not None and (type(self.hypothesis) is not PerspectiveHypothesis or self.hypothesis.pin!=self.pin)):
            raise ValueError('bounded explicit current repair question intent required')


@dataclass(frozen=True)
class LocalRepairIntent:
    """Explicit hypothesis over every complete local observed conflict repair.

    No repair is written to HKB; invariance is conditional on the declared
    scope/grammar/repair semantics, never empirical authority.
    """
    pin: CatalogPin
    laws: tuple
    query: Query

    def __post_init__(self):
        if type(self.pin) is not CatalogPin or type(self.laws) is not tuple or not isinstance(self.query,Query) or self.query.object is not None:
            raise ValueError('exact explicit caller repair catalog and open query required')


@dataclass(frozen=True)
class NestedScheduleIntent:
    """Bounded external evidence plan utility; never performs observation."""
    pin: CatalogPin
    catalog: LawCatalog
    laws: tuple
    query: Query
    observation_budget:int
    targets:tuple|None=None
    include_revalidation:bool=False
    exclusions:tuple=()
    pairwise_distinct_leaves:bool=False
    method:str='components'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.catalog) is not LawCatalog
            or type(self.laws) is not tuple or not isinstance(self.query,Query)
            or self.query.object is not None or type(self.observation_budget) is not int
            or not 0<=self.observation_budget<=8192 or (self.targets is not None and
            (type(self.targets) is not tuple or not all(type(t) is EvidenceTarget for t in self.targets)))
            or type(self.include_revalidation) is not bool or type(self.exclusions) is not tuple
            or type(self.pairwise_distinct_leaves) is not bool
            or self.method not in ('components','factored_components','exact_union','greedy')):
            raise ValueError('explicit bounded conditional evidence schedule required')


@dataclass(frozen=True)
class RightContinuationIntent:
    """Explicit same-call staged right-linear evaluation, final certificate only."""
    pin: CatalogPin
    laws: tuple
    query: Query
    admission_budget:int
    verification_reserve:int
    stage_caps:tuple

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.laws) is not tuple
            or not isinstance(self.query,Query) or self.query.object is not None
            or type(self.admission_budget) is not int or self.admission_budget<0
            or type(self.verification_reserve) is not int or self.verification_reserve<0
            or type(self.stage_caps) is not tuple or not 1<=len(self.stage_caps)<=8
            or any(type(x) is not int or x<0 for x in self.stage_caps)):
            raise ValueError('bounded staged right continuation required')


@dataclass(frozen=True)
class NestedEvidenceIntent:
    """Explicit conditional evidence obligations; never creates observations."""
    pin: CatalogPin
    catalog: LawCatalog
    laws: tuple
    query: Query
    exclusions: tuple=()
    pairwise_distinct_leaves: bool=False
    mode: str='projected_shared_frontier'

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.catalog) is not LawCatalog
            or type(self.laws) is not tuple or not isinstance(self.query,Query)
            or self.query.object is not None or type(self.exclusions) is not tuple
            or type(self.pairwise_distinct_leaves) is not bool
            or self.mode not in ('shared_frontier','repeated_frontier','projected_shared_frontier','projected_repeated_frontier')
            or self.pairwise_distinct_leaves and self.mode.startswith('projected')):
            raise ValueError('explicit bounded evidence obligation mode required')


@dataclass(frozen=True)
class SourceBatchIntent:
    """Bounded same-query source exclusion requests; no reuse of results."""
    pin: CatalogPin
    catalog: LawCatalog
    laws: tuple
    query: Query
    requests: tuple

    def __post_init__(self):
        if (type(self.pin) is not CatalogPin or type(self.catalog) is not LawCatalog
                or type(self.laws) is not tuple or not isinstance(self.query,Query)
                or self.query.object is not None or type(self.requests) is not tuple
                or not all(type(r) is SourceExclusionRequest for r in self.requests)):
            raise ValueError('explicit same-query source diagnostic batch required')


@dataclass(frozen=True)
class SourceDiverseIntent:
    """Explicit caller nonnegative group utilities, not factual trust."""
    request: GraphRequest
    utilities: tuple
    compatibility_contract: str=COMPATIBILITY_CONTRACT

    def __post_init__(self):
        if not isinstance(self.request,GraphRequest) or type(self.utilities) is not tuple:
            raise ValueError('bounded request and explicit utility tuple required')
        if self.compatibility_contract!=COMPATIBILITY_CONTRACT:
            raise ValueError('source grouping theorem requires exact classifier contract')


@dataclass(frozen=True)
class PropositionDiverseIntent:
    """Distinct proposition utility, not source independence or truth."""
    request: GraphRequest
    utilities: tuple
    compatibility_contract: str=PROPOSITION_CONTRACT

    def __post_init__(self):
        if not isinstance(self.request,GraphRequest) or type(self.utilities) is not tuple:
            raise ValueError('bounded request and explicit proposition utility tuple required')
        if self.compatibility_contract!=PROPOSITION_CONTRACT:
            raise ValueError('proposition theorem requires exact classifier contract')


@dataclass(frozen=True)
class CardinalityIntent:
    """Standalone exact maximum compatibility under the pinned classifier.

    Does not build a materialized compatibility graph. Duplicate observation
    rows count for cardinality only, not for source independence or truth.
    """
    request: GraphRequest
    compatibility_contract: str=PROPOSITION_CONTRACT

    def __post_init__(self):
        if not isinstance(self.request,GraphRequest) or self.compatibility_contract!=PROPOSITION_CONTRACT:
            raise ValueError('exact current classifier contract required')


@dataclass(frozen=True)
class MaximalTopologyIntent:
    """Standalone bounded exact maximal enumeration; graph-sunk BK retained."""
    request: GraphRequest
    output_limit:int=16
    guarded:bool=True
    compatibility_contract:str=PROPOSITION_CONTRACT

    def __post_init__(self):
        if (not isinstance(self.request,GraphRequest) or type(self.output_limit) is not int
            or not 1<=self.output_limit<=32 or type(self.guarded) is not bool
            or self.compatibility_contract!=PROPOSITION_CONTRACT):
            raise ValueError('bounded maximal output and exact current classifier required')


@dataclass(frozen=True)
class GraphIntent:
    request: GraphRequest
    # The task asks for compatibility or hypothesis, never a new evidence fact.
    purpose: str='maximum_compatibility'
    solver: str='static_color'
    k: int=3
    numerator: int=2
    denominator: int=3
    output_limit: int=16

    def __post_init__(self):
        if not isinstance(self.request,GraphRequest):raise ValueError('current graph request required')
        eligible={
            'maximum_compatibility':{'reference_color','reference_plain','static_color','independent_certificate'},
            'compatibility_interval':{'escrow_cover','incremental_partition','hybrid_three'},
            'maximal_compatibility':{'pivot','degeneracy_pivot','component'},
            'kplex_hypothesis':{'reference','pruned'},
            'quasiclique_hypothesis':{'reference','pruned'},
            'kplex_interval':{'direct_cover','weighted_cover','hard_cover','disjoint_cover'},
            'quasiclique_interval':{'direct_cover','weighted_cover','hard_cover','disjoint_cover'}}
        if self.purpose not in eligible or self.solver not in eligible[self.purpose]:
            raise ValueError('solver cannot implement declared epistemic intent')
        if type(self.output_limit) is not int or not 1<=self.output_limit<=32:
            raise ValueError('bounded output limit required')
        if type(self.k) is not int or not 1<=self.k<=128:
            raise ValueError('invalid k')
        if (type(self.numerator) is not int or type(self.denominator) is not int or
                not 1<=self.numerator<=self.denominator<=1000000):
            raise ValueError('invalid rational degree threshold')
        # Empirically qualified relaxed pruner only for locked parameters.
        if self.solver=='pruned' and self.purpose=='kplex_hypothesis' and self.k!=3:
            raise ValueError('pruned k-plex not qualified for this parameter')
        if self.solver=='pruned' and self.purpose=='quasiclique_hypothesis' and (self.numerator,self.denominator) not in ((1,2),(2,3)):
            raise ValueError('pruned QC not qualified for this parameter')


def _limit(cap):
    if type(cap) is not int or cap<0:raise ValueError('nonnegative work cap required')
    return cap


def _shape(cap,max_edges=128):
    return ExtractionBudget(max_work_units=cap,max_candidates=min(128,cap),max_seeds=min(8,cap),
                            max_roles=min(16,cap),max_role_checks=cap,max_lookups=cap,max_rows=cap,
                            max_edges=min(max_edges,cap),max_nodes=min(max_edges+1,cap+1))


def dispatch(world, intent, *,budget:int, navigation:NavigationBatch|None=None,
             resources:ResourceHint|None=None,hkb_binding:HKBReadBinding|None=None,
             audit_mode:str='metered',build_mode:str='exact') -> CognitiveResult:
    """One HKB query, explicit admissible result class, hard accounting cap.

    Search units and HKB pooled units are declared logical accounting units;
    Python graph construction and final witness audit are separately reserved
    conservatively by shape, not advertised as measured CPU time/ATP. Unused
    reservation is not refunded. Identical menu comparisons include this same
    reservation and never compare it with native physical work.
    """
    budget=_limit(budget)
    if audit_mode not in ('metered','legacy_shape') or build_mode not in ('exact','legacy_shape','selected','grouped','view_selected'):
        raise ValueError('invalid audit or build mode')
    if isinstance(intent,RelationIntent):
        owner,generation,context=intent.owner,intent.generation,intent.context
        purpose='relation' if intent.laws else 'fact'
    elif isinstance(intent,LogicalReuseIntent):
        p=intent.task.pin;owner,generation,context=p.owner,p.generation,p.context
        purpose='samecall_logical_authorization_reuse'
    elif isinstance(intent,LogicalAlternativesIntent):
        p=intent.task.pin;owner,generation,context=p.owner,p.generation,p.context
        purpose='conditional_logical_alternatives'
    elif isinstance(intent,ClarificationSequenceIntent):
        req=intent.navigation_intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='conditional_navigation_clarification_sequence'
    elif isinstance(intent,HypothesisRefinementIntent):
        p=intent.pin;owner,generation,context=p.owner,p.generation,p.context
        purpose='current_competing_path_hypotheses'
    elif isinstance(intent,MultiRoleReadIntent):
        req=intent.task.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='observed_selected_multirole_alternatives'
    elif isinstance(intent,ContextReadIntent):
        owner,generation,context=intent.task.owner,intent.task.generation,'multiple_scopes'
        purpose='current_context_comparison'
    elif isinstance(intent,RecursiveSourceCutsIntent):
        p=intent.pin;owner,generation,context=p.owner,p.generation,p.context
        purpose='recursive_conditional_source_exclusion_cuts'
    elif isinstance(intent,SourceCutsIntent):
        p=intent.pin;owner,generation,context=p.owner,p.generation,p.context
        purpose='minimal_conditional_source_exclusion_cuts'
    elif isinstance(intent,EvidenceSequenceIntent):
        p=intent.pin;owner,generation,context=p.owner,p.generation,p.context
        purpose='conditional_evidence_stage_sequence'
    elif isinstance(intent,FocusSourceTopKIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='focused_competing_object_source_set_hypotheses'
    elif isinstance(intent,FocusTopKIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='focused_competing_structural_hypotheses'
    elif isinstance(intent,ClarificationIntent):
        req=intent.navigation_intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='conditional_navigation_clarification'
    elif isinstance(intent,LogicalTask):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='adaptive_logical_task'
    elif isinstance(intent,RepairQuestionIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='local_repair_disambiguation_questions'
    elif isinstance(intent,PerspectiveIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='conditioned_local_repair_hypotheses'
    elif type(intent) is ObservedSourceAllocationIntent:
        p=intent.task.pattern;owner,generation,context=p.owner,p.generation,p.context
        purpose='finite_observed_source_label_'+intent.objective
    elif type(intent) is ObservedCutsetCountIntent:
        p=intent.task.pattern;owner,generation,context=p.owner,p.generation,p.context
        purpose='finite_observed_cutset_count'
    elif type(intent) is ObservedTreewidthCountIntent:
        p=intent.task.pattern;owner,generation,context=p.owner,p.generation,p.context
        purpose='finite_observed_width2_count'
    elif type(intent) is ObservedFactorizedIntent:
        p=intent.task.pattern;owner,generation,context=p.owner,p.generation,p.context
        purpose='finite_observed_factorized_count'
    elif type(intent) is ObservedConjunctiveIntent:
        p=intent.task;owner,generation,context=p.owner,p.generation,p.context
        purpose='finite_observed_conjunctive_patterns'
    elif type(intent) is CompleteGeometryGateIntent:
        req=intent.task.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='complete_geometry_gate_only'
    elif isinstance(intent,ScreenedNavigationIntent):
        req=intent.navigation_intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='screened_navigation_alternatives'
    elif isinstance(intent,LocalRepairIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='local_repair_hypotheses'
    elif isinstance(intent,NestedScheduleIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='nested_conditional_evidence_schedule'
    elif isinstance(intent,RightContinuationIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='right_recursive_continuation'
    elif isinstance(intent,NestedEvidenceIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='nested_evidence_obligations'
    elif isinstance(intent,SourceBatchIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='nested_conditional_source_batch'
    elif isinstance(intent,NestedSourceIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='nested_conditional_source_diagnostic'
    elif type(intent) is ObservedSufficientTask:
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose=OBSERVED_SUFFICIENT_OBJECTIVE
    elif isinstance(intent,ObservationIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='observation_only'
    elif type(intent) is RecursiveGoalOverlayIntent:
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='recursive_finite_hypothetical_goal_overlays'
    elif type(intent) is RecursiveHypotheticalConflictIntent:
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose=('recursive_finite_hypothetical_conflicts' if intent.mode=='conflicts'
                 else 'recursive_finite_hypothetical_joint_diagnostic')
    elif type(intent) is RecursiveHypotheticalIntent:
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='recursive_finite_hypothetical_completion'
    elif type(intent) is RecursiveMultiRootIntent:
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='recursive_current_multi_root_relation'
    elif type(intent) is RecursiveSourceSensitivityIntent:
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='recursive_current_single_source_sensitivity'
    elif type(intent) is RecursiveWhyNotIntent:
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='recursive_current_why_not'
    elif isinstance(intent,RecursiveIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='recursive_conditional_relation'
    elif isinstance(intent,NestedIntent):
        owner,generation,context=intent.pin.owner,intent.pin.generation,intent.pin.context
        purpose='nested_conditional_relation'
    elif isinstance(intent,NavigationIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='navigation_alternatives'
    elif isinstance(intent,MaximalTopologyIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='maximal_topology_witnesses'
    elif type(intent) is LargeCardinalityIntent:
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose=LARGE_CARDINALITY_PURPOSE
    elif isinstance(intent,CardinalityIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='compatibility_cardinality_witness'
    elif isinstance(intent,PropositionDiverseIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='proposition_diverse_compatibility_witness'
    elif isinstance(intent,SourceDiverseIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose='source_diverse_compatibility_witness'
    elif isinstance(intent,GraphIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose=intent.purpose
    else:raise ValueError('explicit task intent required')
    if generation!=world.version:
        return CognitiveResult(purpose,owner,generation,context,budget,0,'refused','stale_generation')
    try:
        if resources is not None and type(resources) is not ResourceHint:
            raise ValueError('invalid resource hint type')
        cap=budget if resources is None else ResourceHint.limit(resources,budget,owner,generation)
        if type(cap) is not int or not 0<=cap<=budget:raise ValueError('invalid effective resource cap')
    except ValueError:
        return CognitiveResult(purpose,owner,generation,context,budget,0,'refused','invalid_resource_hint')
    if type(intent) is LargeCardinalityIntent:
        return read_large_cardinality(world,intent,budget=budget,cap=cap,binding=hkb_binding,navigation=navigation,audit_mode=audit_mode,build_mode=build_mode)
    if type(intent) is ObservedSufficientTask:
        return _dispatch_current_explicit(world,intent,budget=budget,cap=cap,navigation=navigation,hkb_binding=hkb_binding,
                                          audit_mode=audit_mode,build_mode=build_mode)
    if isinstance(intent,ObservationIntent):
        return _dispatch_current_explicit(world,intent,budget=budget,cap=cap,navigation=navigation,hkb_binding=hkb_binding)
    if isinstance(intent,LogicalReuseIntent):
        if navigation is not None:raise ValueError('logical reuse requires explicit current identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=orchestrate_reused(hkb_binding,world,intent.task,budget=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work)
    if isinstance(intent,LogicalAlternativesIntent):
        if not isinstance(navigation,NavigationBatch) or not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_actual_binding_or_navigation_batch')
        op=read_shared_logical_alternatives if intent.policy in SHARED_POLICIES else read_logical_alternatives
        r=op(hkb_binding,world,intent.task,navigation,budget=cap,policy=intent.policy)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work,
                               cost_scope='pooled_selected_batch_and_independent_logical_reads')
    if isinstance(intent,MultiRoleReadIntent):
        if not isinstance(navigation,NavigationBatch) or not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_actual_binding_or_navigation_batch')
        r=read_multirole_navigation(hkb_binding,world,intent.task,navigation,budget=cap,method=intent.method,limits=intent.limits)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_complete_geometry_and_independent_role_slots')
    if isinstance(intent,ContextReadIntent):
        if navigation is not None:raise ValueError('context comparison requires explicit named subjects')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        if intent.mode=='full_pairs':
            r=read_context_comparison(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits)
        else:
            op=read_context_comparison_groups if intent.mode=='groups' else read_context_requested_pairs
            r=op(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits,
                 pair_requests=intent.pair_requests,expand_all=intent.expand_all)
        # Multiple scopes is descriptive; individual actual scope pins in
        # the output remain separate and never establish a combined scope.
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_independently_verified_scopes_and_requested_comparisons')
    if isinstance(intent,RecursiveSourceCutsIntent):
        if navigation is not None:raise ValueError('recursive source diagnostic requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=recursive_source_cuts(hkb_binding,world,intent.pin,intent.query,intent.laws,target=intent.target,
                              total_work_units=cap,source_budget=intent.source_limits,cut_budget=intent.limits,
                              caller_exclusions=intent.exclusions,protected_groups=intent.protected_groups,
                              head_group=intent.head_group,pairwise=intent.pairwise,method=intent.method,linear_mode=intent.linear_mode)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work,cost_scope='pooled_current_recursive_cut_and_independent_grounded_requalification')
    if isinstance(intent,SourceCutsIntent):
        if navigation is not None:raise ValueError('source exclusion diagnostic requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=minimal_source_cuts(world,intent.query,target=intent.target,binding=hkb_binding,catalog=intent.catalog,
                              pin=intent.pin,laws=intent.laws,total_work_units=cap,cut_budget=intent.limits,
                              caller_exclusions=intent.exclusions,protected_groups=intent.protected_groups,
                              head_group=intent.head_group,pairwise_distinct_leaves=intent.pairwise_distinct_leaves,method=intent.method)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work,
                               cost_scope='pooled_current_source_cut_dual_and_independent_requalification')
    if isinstance(intent,EvidenceSequenceIntent):
        if navigation is not None:raise ValueError('evidence sequence requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=plan_evidence_sequence(hkb_binding,world,intent.query,pin=intent.pin,laws=intent.laws,offers=intent.offers,
                                 total_work_units=cap,caller_exclusions=intent.exclusions,
                                 pairwise_distinct_leaves=intent.pairwise_distinct_leaves,mode=intent.mode)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_evidence_sequence_independent_final_replay')
    if isinstance(intent,ClarificationSequenceIntent):
        if not isinstance(navigation,NavigationBatch) or not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_actual_binding_or_navigation_batch')
        r=clarify_depth_sequence(hkb_binding,world,intent.navigation_intent,navigation,menu=intent.menu,
                             offers=intent.offers,total_work_units=cap,limits=intent.limits)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_menu_depth_sequence_independent_replay')
    if isinstance(intent,HypothesisRefinementIntent):
        if navigation is not None:raise ValueError('competing path refinement requires explicit subject')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=refine(hkb_binding,world,intent.laws,intent.pin,intent.selection,intent.query,
                 budget=replace(intent.limits,max_work_units=min(cap,intent.limits.max_work_units)),
                 method=intent.method,prior=intent.prior)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,'current_competing_direct_paths',r,
                               relation_work=r.work,cost_scope='pooled_current_candidate_and_independent_path_replay_caller_selection_separate')
    if isinstance(intent,ClarificationIntent):
        if not isinstance(navigation,NavigationBatch) or not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_actual_binding_or_navigation_batch')
        r=clarify_navigation(hkb_binding,world,intent.navigation_intent,navigation,menu=intent.menu,
                             total_work_units=cap,method=intent.method,limits=intent.limits)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_candidate_and_question_plan')
    if isinstance(intent,LogicalTask):
        if navigation is not None:raise ValueError('logical task requires explicit current identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=orchestrate(hkb_binding,world,intent,budget=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work)
    if isinstance(intent,RepairQuestionIntent):
        if navigation is not None:raise ValueError('question planning requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=read_repair_questions(hkb_binding,world,intent.pin,intent.query,intent.laws,total_work_units=cap,
                              max_questions=intent.max_questions,method=intent.method,hypothesis=intent.hypothesis)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work_units)
    if isinstance(intent,PerspectiveIntent):
        if navigation is not None:raise ValueError('perspective requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=certified_perspective(hkb_binding,world,intent.pin,intent.query,intent.laws,intent.hypothesis,total_work_units=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work)
    if type(intent) is ObservedSourceAllocationIntent:
        if navigation is not None:raise ValueError('observed source-label allocation requires explicit selected named tuple')
        if type(hkb_binding) is not HKBReadBinding:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .law_catalog import MAX_WORK
        if cap>MAX_WORK:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','bounded_observed_source_label_cap_required')
        if intent.objective=='distinct':
            r=qualify_distinct_sources(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits)
            if type(r) is not DistinctSourceResult:
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_distinct_label_certificate_required',relation_work=cap)
            if (r.request!=intent.task or r.qualified!=(r.status in ('distinct_labels','insufficient_distinct_labels','unqualified_observed_pattern')) or
                    r.qualified and not r.current_pin_verified or
                    r.status=='distinct_labels' and (len(r.choices)!=len(intent.task.pattern.atoms) or r.deficit is not None) or
                    r.status=='insufficient_distinct_labels' and (r.choices or r.deficit is None) or
                    r.status not in ('distinct_labels','insufficient_distinct_labels') and (r.choices or r.deficit is not None)):
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_distinct_label_certificate_required',relation_work=r.work_units)
        elif intent.objective=='stability':
            r=qualify_source_stability(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits)
            if type(r) is not SourceStabilityResult:
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_complete_stability_certificate_required',relation_work=cap)
            if (r.request!=intent.task or r.jointly_feasible_allowed_edges or
                    r.qualified!=(r.status in ('exact_source_allocation_stability','unqualified_observed_pattern')) or
                    r.qualified and (not r.current_pin_verified or type(r.allocation) is not SourceCapacityResult or
                        r.allocation.request!=intent.task or not r.allocation.current_pin_verified) or
                    r.stability_independently_verified!=(r.status=='exact_source_allocation_stability') or
                    r.stability_independently_verified and (not r.allocation.capacity_independently_verified or
                        len(r.occurrences)!=len(intent.task.pattern.atoms)) or
                    not r.stability_independently_verified and r.occurrences or
                    r.status=='unqualified_observed_pattern' and r.allocation.capacity is not None or
                    not r.qualified and r.allocation is not None):
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_complete_stability_certificate_required',relation_work=r.work_units)
        elif intent.objective=='resilience':
            r=qualify_source_resilience(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits)
            if type(r) is not SourceResilienceResult:
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_minimum_deletion_certificate_required',relation_work=cap)
            n=len(intent.task.pattern.atoms)
            if (r.request!=intent.task or r.deletion_permitted or
                    r.qualified!=(r.status in ('exact_source_label_resilience','unqualified_observed_pattern')) or
                    r.qualified and (not r.current_pin_verified or type(r.allocation) is not SourceCapacityResult or
                        r.allocation.request!=intent.task or not r.allocation.current_pin_verified) or
                    r.resilience_independently_verified!=(r.status=='exact_source_label_resilience') or
                    r.resilience_independently_verified and (not r.allocation.capacity_independently_verified or
                        type(r.minimum_removals) is not int or type(r.distinct_labels_considered) is not int or
                        not 0<=r.minimum_removals<=r.distinct_labels_considered or
                        type(r.witness) is not SourceDeletionWitness or
                        type(r.witness.hall_atoms) is not tuple or not 1<=len(r.witness.hall_atoms)<=n or
                        type(r.witness.neighborhood) is not tuple or len(r.witness.neighborhood)>r.distinct_labels_considered or
                        type(r.witness.removed_labels) is not tuple or len(r.witness.removed_labels)!=r.minimum_removals or
                        len(r.witness.neighborhood)-r.minimum_removals>=len(r.witness.hall_atoms) or
                        r.minimum_removals==0 and (r.allocation.capacity>=n or r.guaranteed_safe_deletions is not None or r.independent_subsets_checked!=0) or
                        r.minimum_removals>0 and (r.allocation.capacity!=n or r.guaranteed_safe_deletions!=r.minimum_removals-1 or
                            r.independent_subsets_checked!=(1<<n)-1 or
                            len(r.witness.neighborhood)-len(r.witness.hall_atoms)+1!=r.minimum_removals)) or
                    not r.resilience_independently_verified and (r.minimum_removals is not None or
                        r.guaranteed_safe_deletions is not None or r.witness is not None or r.distinct_labels_considered or r.independent_subsets_checked) or
                    r.status=='unqualified_observed_pattern' and r.allocation.capacity is not None or
                    not r.qualified and r.allocation is not None):
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_minimum_deletion_certificate_required',relation_work=r.work_units)
        else:
            r=qualify_source_capacity(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits)
            if type(r) is not SourceCapacityResult:
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_equal_cover_certificate_required',relation_work=cap)
            if (r.request!=intent.task or r.qualified!=(r.status in ('exact_source_label_capacity','unqualified_observed_pattern')) or
                    r.qualified and not r.current_pin_verified or
                    r.capacity_independently_verified!=(r.status=='exact_source_label_capacity') or
                    r.capacity_independently_verified and (r.cover is None or type(r.capacity) is not int or type(r.shortage) is not int or
                        r.capacity!=len(r.matched) or r.shortage!=len(r.unmatched_atoms) or
                        r.capacity+r.shortage!=len(intent.task.pattern.atoms) or len(r.cover.atoms)+len(r.cover.source_groups)!=r.capacity) or
                    not r.capacity_independently_verified and (r.capacity is not None or r.shortage is not None or r.matched or r.unmatched_atoms or r.cover is not None)):
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_equal_cover_certificate_required',relation_work=r.work_units)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_selected_slots_and_independent_source_label_matching')
    if type(intent) is ObservedCutsetCountIntent:
        if navigation is not None:raise ValueError('observed cutset count requires explicit named finite domains')
        if type(hkb_binding) is not HKBReadBinding:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .law_catalog import MAX_WORK
        if cap>MAX_WORK:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','bounded_observed_count_cap_required')
        if type(intent.slot_intake) is not str or intent.slot_intake not in ('generic','compact_depth_one'):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','explicit_finite_slot_intake_required')
        if intent.slot_intake=='compact_depth_one':
            r=read_cutset_count(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits,slot_intake='compact_depth_one')
        else:
            r=read_cutset_count(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits)
        if r.count_independently_verified and (not r.decomposition_independently_verified or not r.condition_coverage_independently_verified
                or r.conditions_checked!=r.cutset_universe
                or intent.method=='condition_grouped' and not r.class_membership_independently_verified):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','complete_condition_coverage_required',relation_work=r.work_units)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_scoped_slots_conditioned_residual_forest_and_independent_count')
    if type(intent) is ObservedTreewidthCountIntent:
        if navigation is not None:raise ValueError('observed width-two count requires explicit named finite domains')
        if type(hkb_binding) is not HKBReadBinding:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .law_catalog import MAX_WORK
        if cap>MAX_WORK:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','bounded_observed_count_cap_required')
        if type(intent.slot_intake) is not str or intent.slot_intake not in ('generic','compact_depth_one'):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','explicit_finite_slot_intake_required')
        if intent.slot_intake=='compact_depth_one':
            r=read_treewidth_count(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits,slot_intake='compact_depth_one')
        else:
            r=read_treewidth_count(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_scoped_slots_width2_decomposition_and_independent_count_tables')
    if type(intent) is ObservedFactorizedIntent:
        if navigation is not None:raise ValueError('observed count requires explicit named finite domains')
        if type(hkb_binding) is not HKBReadBinding:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .law_catalog import MAX_WORK
        if cap>MAX_WORK:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','bounded_observed_count_cap_required')
        if type(intent.slot_intake) is not str or intent.slot_intake not in ('generic','compact_depth_one'):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','explicit_finite_slot_intake_required')
        if intent.slot_intake=='compact_depth_one':
            r=read_factorized_patterns(hkb_binding,world,intent.task,budget=cap,method=intent.method,
                                       qualification=intent.qualification,limits=intent.limits,slot_intake='compact_depth_one')
        else:
            r=read_factorized_patterns(hkb_binding,world,intent.task,budget=cap,method=intent.method,
                                       qualification=intent.qualification,limits=intent.limits)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_scoped_slots_and_independent_finite_observed_count_blocks')
    if type(intent) is ObservedConjunctiveIntent:
        if navigation is not None:raise ValueError('observed conjunctive queries require explicit named domains')
        if type(hkb_binding) is not HKBReadBinding:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .law_catalog import MAX_WORK
        if cap>MAX_WORK:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','bounded_observed_pattern_cap_required')
        r=read_observed_patterns(hkb_binding,world,intent.task,budget=cap,method=intent.method,limits=intent.limits)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units,cost_scope='pooled_current_scoped_slots_and_independent_complete_observed_patterns')
    if type(intent) is CompleteGeometryGateIntent:
        if not isinstance(navigation,NavigationBatch) or not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_actual_binding_or_navigation_batch')
        from .navigation_overflow_gate import read_complete_gate
        r=read_complete_gate(hkb_binding,world,intent.task,navigation,budget=cap,method=intent.method,partition=intent.role_partition)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,'geometry_only_no_typed_slot_output',r,
                               relation_work=r.work_units,cost_scope='pooled_complete_only_geometry_gate_no_slot_read')
    if isinstance(intent,ScreenedNavigationIntent):
        if not isinstance(navigation,NavigationBatch) or not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_actual_binding_or_navigation_batch')
        r=read_screened_navigation(hkb_binding,world,intent.navigation_intent,navigation,budget=cap,method=intent.method)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.read.status,r.read.reason,r,
                               view_digest=r.read.view_digest,relation_work=r.work_units,
                               cost_scope='pooled_explicit_coordinate_and_independent_candidate_scan')
    if isinstance(intent,LocalRepairIntent):
        if navigation is not None:raise ValueError('repair query requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=certified_repair_analysis(hkb_binding,world,intent.pin,intent.query,intent.laws,
                    total_work_units=cap,shared=True,indexed=True,completeness_mode='partition')
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work)
    if isinstance(intent,NestedScheduleIntent):
        if navigation is not None:raise ValueError('evidence schedule requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=schedule_nested_evidence(world,intent.query,binding=hkb_binding,catalog=intent.catalog,pin=intent.pin,laws=intent.laws,
                total_work_units=cap,observation_budget=intent.observation_budget,targets=intent.targets,
                include_revalidation=intent.include_revalidation,method=intent.method,caller_exclusions=intent.exclusions,
                pairwise_distinct_leaves=intent.pairwise_distinct_leaves)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work_units)
    if isinstance(intent,RightContinuationIntent):
        if navigation is not None:raise ValueError('continuation requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=read_right_staged(hkb_binding,world,intent.pin,intent.query,intent.laws,total_work_units=cap,
                           admission_budget=intent.admission_budget,verification_reserve=intent.verification_reserve,
                           stage_caps=intent.stage_caps)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work)
    if isinstance(intent,NestedEvidenceIntent):
        if navigation is not None:raise ValueError('evidence obligation requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=plan_nested_evidence(world,intent.query,binding=hkb_binding,catalog=intent.catalog,pin=intent.pin,laws=intent.laws,
                    total_work_units=cap,caller_exclusions=intent.exclusions,pairwise_distinct_leaves=intent.pairwise_distinct_leaves,
                    mode=intent.mode,verify_frontier=True)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work_units)
    if isinstance(intent,SourceBatchIntent):
        if navigation is not None:raise ValueError('source batch requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=qualify_nested_source_batch(world,intent.query,intent.requests,binding=hkb_binding,catalog=intent.catalog,
                     pin=intent.pin,laws=intent.laws,total_work_units=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units)
    if isinstance(intent,NestedSourceIntent):
        if navigation is not None:raise ValueError('source diagnostic requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=read_qualified_sources(world,intent.query,binding=hkb_binding,catalog=intent.catalog,
                  pin=intent.pin,laws=intent.laws,total_work_units=cap,
                  caller_exclusions=intent.exclusions,pairwise_distinct_leaves=intent.pairwise_distinct_leaves,
                  mode=intent.operator,qualification=intent.qualification)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units)
    if type(intent) is RecursiveGoalOverlayIntent:
        if navigation is not None:raise ValueError('goal overlay requires explicit finite typed proposal menu')
        if type(hkb_binding) is not HKBReadBinding:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .regular_goal_overlays import GoalOverlayResult,evaluate_hypothetical_goal_overlays
        r=evaluate_hypothetical_goal_overlays(hkb_binding,world,intent.pin,intent.query,intent.laws,
             targets=intent.targets,proposals=intent.proposals,pairs=intent.pairs,total_work_units=cap,
             declared_universe=intent.declared_universe,method=intent.method,evidence=intent.evidence)
        # No public hypothetical receipt may acquire actual/native authority.
        if (type(r) is not GoalOverlayResult or type(r.work) is not int or not 0<=r.work<=cap
            or r.pin!=intent.pin or r.query!=intent.query or r.targets!=intent.targets
            or r.proposals!=intent.proposals or r.pairs!=intent.pairs
            or r.method!=intent.method or r.evidence!=intent.evidence
            or r.finite_declared_universe_only is not True
            or any(x is not False for x in (r.possible_worlds_complete,r.full_minimal_family_claim,
                       r.hkb_support_qualified,r.execution_permitted,r.write_permitted))
            or type(r.complete) is not bool
            or r.complete!=(r.status=='complete_finite_goal_overlays')
            or not r.complete and (r.current_goals or r.outcomes or r.singleton_ranges)):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_finite_overlay_certificate_required',relation_work=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work)
    if type(intent) is RecursiveHypotheticalConflictIntent:
        if navigation is not None:raise ValueError('hypothetical conflict diagnostic requires explicit finite typed proposals')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        if intent.mode=='conflicts':
            from .hypothetical_conflicts import minimal_hypothetical_conflicts
            run=minimal_hypothetical_conflicts
        else:
            from .hypothetical_conflict_prune import joint_hypothetical_conflicts_and_completion
            run=joint_hypothetical_conflicts_and_completion
        r=run(hkb_binding,world,intent.pin,intent.query,intent.laws,
              target=intent.target,proposals=intent.proposals,total_work_units=cap,
              declared_universe=intent.declared_universe,method=intent.method)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work)
    if type(intent) is RecursiveHypotheticalIntent:
        if navigation is not None:raise ValueError('hypothetical completion requires explicit finite typed proposals')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .regular_hypothetical import minimal_hypothetical_completion
        r=minimal_hypothetical_completion(hkb_binding,world,intent.pin,intent.query,intent.laws,
                    target=intent.target,proposals=intent.proposals,total_work_units=cap,
                    declared_universe=intent.declared_universe,method=intent.method)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work)
    if type(intent) is RecursiveMultiRootIntent:
        if navigation is not None:raise ValueError('multi-root relation requires explicit known roots')
        if type(hkb_binding) is not HKBReadBinding:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .multi_root_regular import MultiRootCertified,MultiRootRegularResult,RootClosure,certified_multi_root_regular_read
        r=certified_multi_root_regular_read(hkb_binding,world,intent.pin,intent.queries,intent.laws,
                                           method=intent.method,total_work_units=cap)
        if (type(r) is not MultiRootCertified or any(type(x) is not int or x<0 for x in (r.work,r.read_work,r.verification_work))
            or r.work!=r.read_work+r.verification_work or r.work>cap or type(r.complete) is not bool
            or r.execution_permitted is not False or r.write_permitted is not False or r.hkb_support_qualified is not False
            or r.complete!=(r.result is not None)
            or r.complete and (type(r.result) is not MultiRootRegularResult or r.result.complete is not True
                or r.result.pin!=intent.pin or r.result.queries!=intent.queries or r.result.method!=intent.method
                or r.result.work!=r.read_work or r.result.execution_permitted is not False
                or r.result.write_permitted is not False or r.result.hkb_support_qualified is not False
                or type(r.result.roots) is not tuple or len(r.result.roots)!=len(intent.queries)
                or any(type(x) is not RootClosure for x in r.result.roots)
                or tuple(x.query for x in r.result.roots)!=intent.queries)):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_multi_root_certificate_required',relation_work=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work)
    if type(intent) is RecursiveSourceSensitivityIntent:
        if navigation is not None:raise ValueError('source sensitivity requires explicit typed roots and labels')
        if type(hkb_binding) is not HKBReadBinding:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        from .multi_root_regular import MultiRootRegularResult
        from .multi_root_source_sensitivity import (MultiRootSourceCertified,MultiRootSourceResult,SourceRootOutcome,
            certified_multi_root_source_sensitivity)
        r=certified_multi_root_source_sensitivity(hkb_binding,world,intent.pin,intent.queries,intent.laws,
            labels=intent.labels,policy=intent.policy,method=intent.method,total_work_units=cap)
        if (type(r) is not MultiRootSourceCertified or any(type(x) is not int or x<0 for x in (r.work,r.base_work,r.read_work,r.verification_work))
            or r.work!=r.base_work+r.read_work+r.verification_work or r.work>cap or type(r.complete) is not bool
            or r.execution_permitted is not False or r.write_permitted is not False or r.complete!=(r.result is not None)
            or r.complete and (r.status!='complete_current_source_sensitivity' or type(r.result) is not MultiRootSourceResult
                or r.result.complete is not True or r.result.pin!=intent.pin or r.result.queries!=intent.queries
                or r.result.labels!=intent.labels or r.result.policy!=intent.policy or r.result.method!=intent.method
                or r.result.execution_permitted is not False or r.result.write_permitted is not False
                or r.result.hkb_support_qualified is not False or r.result.source_authority is not False
                or type(r.result.base) is not MultiRootRegularResult or r.result.base.complete is not True
                or r.result.base.pin!=intent.pin or r.result.base.queries!=intent.queries or r.result.base.work!=r.base_work
                or type(r.result.outcomes) is not tuple or len(r.result.outcomes)!=len(intent.queries)
                or any(type(x) is not SourceRootOutcome or type(x.statuses) is not tuple or len(x.statuses)!=len(intent.labels) for x in r.result.outcomes)
                or tuple(x.query for x in r.result.outcomes)!=intent.queries)):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_source_sensitivity_certificate_required',relation_work=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work)
    if type(intent) is RecursiveWhyNotIntent:
        if navigation is not None:raise ValueError('recursive why-not requires explicit current query')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        if intent.mode=='empty_census':
            from .regular_empty_census import read_right_empty_census
            r=read_right_empty_census(hkb_binding,world,intent.pin,intent.query,intent.laws,
                                     total_work_units=cap,target=intent.target)
        else:
            from .regular_why_not import explain_right_why_not
            r=explain_right_why_not(hkb_binding,world,intent.pin,intent.query,intent.laws,
                                  total_work_units=cap,target=intent.target,shared=intent.mode=='attributed_shared')
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work)
    if isinstance(intent,RecursiveIntent):
        if navigation is not None:raise ValueError('recursive relation requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        if intent.operator in ('regular_left','regular_left_global'):
            r=certified_left_regular_read(hkb_binding,world,intent.pin,intent.query,intent.laws,total_work_units=cap,global_suffix=intent.operator=='regular_left_global')
        elif intent.operator=='transitive_copy_cone':
            # Exact explicit root-only transitive superrelation. Lower roles
            # have inbound copies, not asserted equal to the root. No default
            # fallback, general transitivity claim, or native admission.
            if type(intent) is not RecursiveIntent or type(intent.operator) is not str or type(intent.query) is not Query:
                raise ValueError('exact typed explicit nonlinear copy operator required')
            if type(hkb_binding) is not HKBReadBinding:
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
            from .transitive_copy_cone import TransitiveCopyConeCertified,TransitiveCopyConeResult,certified_transitive_copy_cone_read
            from .transitive_copy_scc import TransitiveSCCResult
            r=certified_transitive_copy_cone_read(hkb_binding,world,intent.pin,intent.query,intent.laws,total_work_units=cap)
            if (type(r) is not TransitiveCopyConeCertified or any(type(x) is not int or x<0 for x in (r.work,r.read_work,r.verification_work))
                or r.work!=r.read_work+r.verification_work or r.work>cap or type(r.complete) is not bool
                or r.execution_permitted is not False or r.write_permitted is not False or r.hkb_support_qualified is not False
                or r.complete!=(r.result is not None)
                or r.complete and (type(r.result) is not TransitiveCopyConeResult or r.result.complete is not True
                    or r.result.pin!=intent.pin or r.result.query!=intent.query or r.result.work!=r.read_work
                    or r.result.root_relation_only is not True or r.result.lower_roles_equal_root_claimed is not False
                    or r.result.execution_permitted is not False or r.result.write_permitted is not False or r.result.hkb_support_qualified is not False
                    or type(r.result.compact) is not TransitiveSCCResult or r.result.compact.complete is not True
                    or r.result.compact.pin!=intent.pin or r.result.compact.query!=intent.query
                    or r.result.compact.execution_permitted is not False or r.result.compact.write_permitted is not False
                    or r.result.compact.hkb_support_qualified is not False)):
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_transitive_cone_certificate_required',relation_work=cap)
        elif intent.operator=='transitive_copy_scc':
            # Exact explicit nonlinear grammar only: mutually reachable
            # unguarded copy roles plus binary composition. No auto fallback,
            # no general transitivity claim for arbitrary declared rules.
            if type(intent) is not RecursiveIntent or type(intent.operator) is not str or type(intent.query) is not Query:
                raise ValueError('exact typed explicit nonlinear copy operator required')
            if type(hkb_binding) is not HKBReadBinding:
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
            from .transitive_copy_scc import TransitiveSCCCertified,TransitiveSCCResult,certified_transitive_scc_read
            r=certified_transitive_scc_read(hkb_binding,world,intent.pin,intent.query,intent.laws,total_work_units=cap)
            if (type(r) is not TransitiveSCCCertified or any(type(x) is not int or x<0 for x in (r.work,r.read_work,r.verification_work))
                or r.work!=r.read_work+r.verification_work or r.work>cap or type(r.complete) is not bool
                or r.execution_permitted is not False or r.write_permitted is not False
                or r.complete!=(r.result is not None)
                or r.complete and (type(r.result) is not TransitiveSCCResult or r.result.complete is not True
                    or r.result.pin!=intent.pin or r.result.query!=intent.query or r.result.work!=r.read_work
                    or r.result.execution_permitted is not False or r.result.write_permitted is not False
                    or r.result.hkb_support_qualified is not False)):
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','current_transitive_scc_certificate_required',relation_work=cap)
        elif intent.operator=='regular_right_shared_prefix':
            # Explicit same-current-call optimization only. Preserve all
            # independent current proof/certificate checks; no auto fallback.
            from .regular_prefix import certified_prefix_regular
            r=certified_prefix_regular(hkb_binding,world,intent.pin,intent.query,intent.laws,total_work_units=cap,
                           query_wide=True,shared_verify=True,min_shared_prefix=2)
        else:
            op={'linear_specialized':certified_linear_read,'regular_right':certified_regular_read,'delta':certified_recursive_read,'static_portfolio':recursive_portfolio_read}[intent.operator]
            r=op(hkb_binding,world,intent.pin,intent.query,intent.laws,total_work_units=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work)
    if isinstance(intent,NestedIntent):
        if navigation is not None:raise ValueError('nested relation requires explicit identity')
        if not isinstance(hkb_binding,HKBReadBinding):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_hkb_binding')
        r=read_qualified_catalog(world,intent.query,binding=hkb_binding,catalog=intent.catalog,
                                 pin=intent.pin,laws=intent.laws,total_work_units=cap,
                                 shared_prefix=intent.shared_prefix,qualification=intent.qualification)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               relation_work=r.work_units)
    if isinstance(intent,NavigationIntent):
        if not isinstance(navigation,NavigationBatch):
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_navigation_batch')
        r=read_navigation(world,intent,navigation,budget=cap)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,
                               view_digest=r.view_digest,relation_work=r.work_units)
    if isinstance(intent,RelationIntent):
        if navigation is not None:raise ValueError('relation identity must be explicit, not inferred from navigation')
        if intent.mode=='obligation_plan':
            r=read_obligations(world,owner=owner,context=context,query=intent.query,laws=intent.laws,budget=cap)
            return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work_units)
        if intent.mode.startswith('support_'):
            method={'support_scalar':'complement_scalar','support_masked':'masked','support_blockers':'masked_blockers'}[intent.mode]
            r=read_support(world,owner=owner,context=context,query=intent.query,laws=intent.laws,budget=cap,method=method)
            return CognitiveResult(purpose,owner,generation,context,budget,cap,r.status,r.reason,r,relation_work=r.work_units)
        if intent.mode=='hkb_visible':
            return _dispatch_current_explicit(world,intent,budget=budget,cap=cap,navigation=navigation,hkb_binding=hkb_binding)
        r=read_path(world,owner=owner,context=context,query=intent.query,laws=intent.laws,
                    budget=cap,audit_laws=intent.audit_laws,independent_plan=True)
        status=r.result.status if r.result is not None else ('refused' if any(x in r.stop for x in ('nonexact_HKB_','noncanonical_HKB_','malformed_current_row_type')) else 'unresolved')
        return CognitiveResult(purpose,owner,generation,context,budget,cap,status,r.stop,r,
                               relation_work=r.work_units)
    work=GraphWork();view=None;out=None;f=None;verified=None;audit_receipt=None;group_audit=None
    def finish(status,why,result=None,cert=False):
        if work.total>cap:raise AssertionError('graph menu exceeded declared cap')
        if world.version!=generation:
            status,why,result,cert='refused','snapshot_changed',None,False
        return CognitiveResult(purpose,owner,generation,context,budget,cap,status,why,result,
                               view.view_digest if view is not None else None,work,
                               independently_certified=cert,query_view=view,
                               pair_evidence=f,view_verification=verified,
                               cost_scope=('pooled_current_source_group_independent_audit' if isinstance(intent,SourceDiverseIntent) else 'pooled_current_proposition_topology_independent_audit' if isinstance(intent,PropositionDiverseIntent) else 'pooled_current_cardinality_topology_independent_audit' if isinstance(intent,CardinalityIntent) else 'pooled_current_maximal_topology_independent_audit' if isinstance(intent,MaximalTopologyIntent) else 'pooled_'+({'exact':'exact_build','selected':'selected_build','grouped':'grouped_build','view_selected':'verified_view_selected_build','legacy_shape':'shape_build'}[build_mode])+'_'+('metered_audit' if audit_mode=='metered' else 'shape_audit')),
                               audit_receipt=audit_receipt,group_audit_receipt=group_audit)
    if isinstance(intent,(FocusTopKIntent,FocusSourceTopKIntent)) and navigation is not None:raise ValueError('focused structural hypothesis requires explicit subject')
    if cap==0:return finish('unresolved','resource_or_work_budget')
    if purpose=='compatibility_interval' and intent.solver in ('incremental_partition','hybrid_three') and (not isinstance(hkb_binding,HKBReadBinding) or build_mode not in ('exact','selected') or audit_mode!='metered'):
        return finish('refused','partition_requires_actual_binding_and_current_metered_pair_graph')
    if purpose in ('kplex_interval','quasiclique_interval','focused_competing_structural_hypotheses','focused_competing_object_source_set_hypotheses') and (type(hkb_binding) is not HKBReadBinding
            or not _binding_current(hkb_binding) or type(world) is not hkb_binding.map_type or audit_mode!='metered'):
        return finish('refused','relaxed_interval_requires_actual_binding_and_current_metered_audit')
    if not world.scope_versions.get(context):return finish('unresolved','absent_current_scope')
    # Full local closed view prerequisite. An incomplete extraction could hide
    # a functional hard conflict, so even relaxed search must not consume it.
    edge_limit=512 if isinstance(intent,(SourceDiverseIntent,PropositionDiverseIntent,CardinalityIntent,MaximalTopologyIntent)) or build_mode in ('grouped','view_selected') or purpose in ('kplex_interval','quasiclique_interval','focused_competing_structural_hypotheses','focused_competing_object_source_set_hypotheses') else 128
    eb=_shape(cap//3,edge_limit)
    if len(req.roles)>eb.max_roles or not eb.max_seeds:
        return finish('unresolved','insufficient_shape_budget')
    try:
        view=extract_view(world,req,eb,owner=owner,navigation=navigation)
    except StaleSnapshot:
        return finish('refused','stale_view_request')
    work=replace(work,extraction=view.cost.work_units)
    if not view.complete:return finish('unresolved','incomplete_current_view')
    vb=_shape(min(cap-work.total,cap//3+eb.max_work_units-work.extraction),edge_limit)
    if purpose in ('kplex_interval','quasiclique_interval'):
        if audit_mode!='metered':
            return finish('unresolved','relaxed_interval_requires_current_independent_audit')
        # The qualified interval owns all remaining current-view verification,
        # graph construction, lower and upper audit accounting. Its aggregate
        # charge is retained, no duplicate extraction/verification or grant.
        op={'direct_cover':qualified_direct_interval,'weighted_cover':qualified_relaxed_interval,'hard_cover':qualified_hard_interval,'disjoint_cover':qualified_disjoint_interval}[intent.solver]
        params={'k':intent.k} if purpose=='kplex_interval' else {'numerator':intent.numerator,'denominator':intent.denominator}
        out=op(world,view,vb,owner=owner,total_budget=cap-work.total,**params)
        charged=work.total+out.work
        if charged>cap:raise AssertionError('relaxed interval cap')
        if world.version!=generation:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','snapshot_changed',relation_work=charged)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,
                               'relaxed_hypothesis_interval' if out.ok else 'unresolved',out.reason,
                               out if out.ok else None,view.view_digest,relation_work=charged,
                               independently_certified=out.independently_optimal,query_view=view,
                               cost_scope='pooled_current_relaxed_interval_independent_audit')
    if isinstance(intent,(FocusTopKIntent,FocusSourceTopKIntent)):
        op=qualified_source_set_topk if isinstance(intent,FocusSourceTopKIntent) else qualified_focus_topk
        out=op(world,view,vb,owner=owner,total_budget=cap-work.total,
                                 focus=intent.focus,top_k=intent.top_k,mode=intent.method)
        charged=work.total+out.work
        if charged>cap:raise AssertionError('focus top-k cap')
        if world.version!=generation:
            return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','snapshot_changed',relation_work=charged)
        return CognitiveResult(purpose,owner,generation,context,budget,cap,
                               'conditional_structural_rank_complete' if out.ranking_complete else 'conditional_structural_rank_partial' if out.ok else 'unresolved',
                               out.reason,out if out.ok else None,view.view_digest,relation_work=charged,
                               independently_certified=out.ranking_complete,query_view=view,
                               cost_scope='pooled_current_focused_hypotheses_independent_audit')
    if purpose=='compatibility_interval' and intent.solver=='hybrid_three':
        out=read_hybrid_interval(hkb_binding,world,view,owner=owner,verification_budget=vb,total_budget=cap-work.total)
        work=replace(work,verification=out.verification_work,record_pair=out.pair_work,
                     graph_build_work=out.build_work,grouping_work=out.identity_work,
                     search=out.solver_work,witness_audit_work=out.audit_work)
        audit_receipt=out.final.audit if out.final is not None else None
        return finish(out.status,out.reason,out,cert=out.independently_optimal)
    if isinstance(intent,MaximalTopologyIntent):
        if audit_mode!='metered':return finish('unresolved','maximal_requires_current_independent_audit')
        op=guarded_maximal_compatibility_witnesses if intent.guarded else maximal_compatibility_witnesses
        out=op(world,view,vb,owner=owner,total_budget=cap-work.total,output_limit=intent.output_limit,
               compatibility_contract=intent.compatibility_contract)
        enum=out.enumeration if intent.guarded else out;verified=enum.verification
        charges=dict(enum.charges)
        prep=sum(charges.get(k,0) for k in ('entry','preparation','selector'))
        search=sum(charges.get(k,0) for k in ('production','output'))
        audit=sum(charges.get(k,0) for k in ('audit_preparation','local_audit','audit_traversal','final_pin'))
        if prep+search+audit!=sum(charges.values()):raise AssertionError('maximal topology ledger mismatch')
        work=replace(work,verification=enum.verification_work,grouping_work=prep,search=search,witness_audit_work=audit)
        if not enum.locally_verified or (not enum.complete and not enum.witnesses):
            return finish('unresolved','maximal_topology:'+enum.reason)
        return finish('maximal_topology_complete' if enum.complete else 'bounded_maximal_witnesses',
                      enum.reason,out,cert=enum.complete)
    if isinstance(intent,CardinalityIntent):
        if audit_mode!='metered':return finish('unresolved','cardinality_requires_independent_current_audit')
        out=cardinality_compatibility_witness(world,view,vb,owner=owner,total_budget=cap-work.total,
                                               compatibility_contract=intent.compatibility_contract)
        verified=out.verification;audit_receipt=out.audit
        work=replace(work,verification=out.verification_work,grouping_work=out.preparation_work,
                     search=out.solver_work,witness_audit_work=out.audit_work)
        if not out.ok:return finish('refused_or_unresolved','cardinality:'+out.reason)
        return finish(purpose,out.reason,out,cert=out.independently_optimal)
    if isinstance(intent,(SourceDiverseIntent,PropositionDiverseIntent)):
        if audit_mode!='metered':return finish('unresolved','source_diversity_requires_current_independent_audit')
        op=proposition_diverse_witness if isinstance(intent,PropositionDiverseIntent) else source_diverse_witness
        out=op(world,view,vb,intent.utilities,owner=owner,
                  total_budget=cap-work.total,compatibility_contract=intent.compatibility_contract)
        verified=out.verification;audit_receipt=out.audit
        work=replace(work,verification=out.verification_work,grouping_work=out.preparation_work,
                     graph_build_work=out.graph_work,search=out.solver_work,witness_audit_work=out.audit_work)
        if not out.ok:return finish('refused_or_unresolved','source_diversity:'+out.reason)
        return finish(purpose,out.reason,out,
                      cert=out.independently_optimal)
    if build_mode=='view_selected':
        selection=select_verified_view_representation(
            world,view,vb,owner=owner,total_budget=cap-work.total)
        verified=selection.verification
        f=selection.representation
        group_audit=f.group_audit
        work=replace(work,verification=selection.verification_work,
                     grouping_work=f.preflight_work,
                     record_pair=f.route_work if f.grouped is None else 0,
                     graph_build_work=f.build_work,
                     group_verification_work=f.audit_work)
        if f.grouped is not None:
            work=replace(work,grouping_work=work.grouping_work+f.route_work)
        if not selection.ok:
            return finish('refused_or_unresolved','view_selection:'+f.reason)
    elif build_mode=='grouped':
        # Same actual closure verification as the pair controls. Low-level
        # grouped inventory has no independent query-closure claim; the outer
        # verified current view is the separate closure authority.
        verified=verify_current_view(world,view,vb,owner=owner)
        work=replace(work,verification=verified.work_units)
        if not verified.ok:return finish('refused_or_unresolved','current_view:'+verified.reason)
        charge=4+2*len(view.edges)
        if charge>cap-work.total:return finish('unresolved','group_inventory_budget')
        f=grouped_fact_graph(world,keys=tuple(e.id for e in view.edges),owner=owner,
              generation=generation,scope=context,scope_version=view.scope_version,
              budget=cap-work.total-charge)
        work=replace(work,grouping_work=charge+f.group_work,
                     graph_build_work=f.build_receipt.work if f.build_receipt is not None else 0)
        if not f.ok:return finish('refused_or_unresolved','grouped_build:'+f.reason)
        group_audit=verify_group_certificate(world,f,owner=owner,budget=cap-work.total)
        work=replace(work,group_verification_work=group_audit.work)
        if not group_audit.ok:return finish('refused_or_unresolved','group_audit:'+group_audit.reason)
    else:
        verified=verify_current_view(world,view,vb,owner=owner)
        work=replace(work,verification=verified.work_units)
        if not verified.ok:return finish('refused_or_unresolved','current_view:'+verified.reason)
        n=len(view.edges)
        if not n:return finish('unresolved','no_current_fact_candidates')
        pairs=n*(n-1)//2
        pair_cap=n+pairs;build_reserve=3*n+4*pairs
        remaining=cap-work.total
        if pair_cap>remaining or (build_mode=='legacy_shape' and pair_cap+build_reserve>remaining):
            return finish('unresolved','pair_or_build_budget')
        f=fact_graph(world,scope=context,version=generation,scope_version=view.scope_version,
                     keys=(e.id for e in view.edges),budget=pair_cap,
                     build_budget=(remaining-pair_cap) if build_mode!='legacy_shape' else None,
                     constructor='selected' if build_mode=='selected' else 'original')
        construction=f.build_receipt.work if build_mode!='legacy_shape' and f.build_receipt is not None else build_reserve
        work=replace(work,record_pair=f.work,graph_build_reserved=build_reserve,graph_build_work=construction)
        if not f.complete or f.graph is None:
            return finish('unresolved','pair_or_exact_build_budget')
    n=f.graph.size
    if not n:return finish('unresolved','no_current_fact_candidates')
    g=f.graph
    if purpose=='compatibility_interval':
        if audit_mode!='metered':
            return finish('unresolved','interval_requires_independent_metered_audit')
        # Combined solver/audit cap, exact online escrow. A verified interval
        # never claims an optimum unless the independently checked bounds meet.
        if intent.solver=='incremental_partition':
            # Trusted internal graph was constructed from independently verified
            # actual current HKB view above. No external graph receipt accepted.
            token=object();remaining=cap-work.total
            search=IncrementalIntervalSearch(hkb_binding,world,f,token=token,total_budget=remaining)
            out=search.advance(world,f,token=token,budget=remaining)
            work=replace(work,search=out.solver_work,witness_audit_work=out.audit_work)
            audit_receipt=out.audit
            if not out.ok:return finish('unresolved','partition:'+out.status)
            return finish('compatibility_interval','equal_certified_bounds' if out.lower==out.upper
                          else 'bounded_certified_gap',out,cert=out.lower==out.upper)
        out=audited_cover_escrow(g,cap-work.total)
        work=replace(work,search=out.result.work if out.result is not None else 0,
                     witness_audit_work=out.audit.work)
        audit_receipt=out.audit
        if not out.ok:return finish('unresolved','interval_audit_budget')
        return finish('compatibility_interval','equal_certified_bounds' if out.audit.lower==out.audit.upper
                      else 'bounded_certified_gap',out,cert=out.audit.lower==out.audit.upper)
    # Reserve enough for the new independent precharged verifier when
    # affordable. If a valid-receipt bound exceeds available work, allocate a
    # capped audit share and fail closed on incomplete validation. Distinct from
    # a raw shape reserve, actual audit work is charged only once.
    if purpose=='maximum_compatibility':
        kind={'static_color':'hybrid','independent_certificate':'root_certificate'}.get(intent.solver,'clique')
    elif purpose=='maximal_compatibility':
        kind='component_enumeration' if intent.solver=='component' else 'enumeration'
    else:
        kind=('relaxed_core_' if intent.solver=='pruned' else '')+('kplex' if purpose=='kplex_hypothesis' else 'qc')
    remaining=cap-work.total
    if audit_mode=='legacy_shape':
        old=4*n*n+4*n+1
        reserve=old*intent.output_limit if purpose=='maximal_compatibility' else old
        if reserve>remaining:return finish('unresolved','witness_audit_budget')
    else:
        bound=worst_case_audit_reserve(n,kind,output_limit=intent.output_limit,k=intent.k,
                                      numerator=intent.numerator,denominator=intent.denominator)
        reserve=bound if bound<=remaining else remaining//2
    work=replace(work,witness_audit_reserved=reserve)
    sb=remaining-reserve
    if purpose=='maximum_compatibility':
        if intent.solver=='static_color':
            out=hybrid_max_clique(g,sb,policy='always_color');search=out.search
            old_check=lambda:verify_hybrid_result(g,out,budget=sb,policy='always_color')
            new_check=lambda ab:audit_hybrid_result(g,out,solver_budget=sb,audit_budget=ab,policy='always_color')
        elif intent.solver=='independent_certificate':
            out=root_certificate_max_clique(g,sb);search=out.search
            old_check=lambda:verify_root_certificate(g,out,budget=sb)
            new_check=lambda ab:audit_root_certificate(g,out,solver_budget=sb,audit_budget=ab)
        else:
            op='max_clique_color' if intent.solver=='reference_color' else 'max_clique_uncolored'
            out=max_clique(g,sb,coloring=intent.solver=='reference_color');search=out
            old_check=lambda:verify_search_result(g,out,budget=sb,operator=op)
            new_check=lambda ab:audit_search_result(g,out,operator=op,solver_budget=sb,audit_budget=ab)
    elif purpose=='maximal_compatibility':
        if intent.solver=='component':
            out=component_maximal_cliques(g,sb,output_limit=intent.output_limit);search=out.result
            old_check=lambda:verify_component_enumeration(g,out,budget=sb,output_limit=intent.output_limit)
            new_check=lambda ab:audit_component_enumeration(g,out,solver_budget=sb,audit_budget=ab,output_limit=intent.output_limit)
        else:
            degeneracy=intent.solver=='degeneracy_pivot'
            out=maximal_cliques(g,sb,output_limit=intent.output_limit,degeneracy=degeneracy,pivoting=True);search=out
            old_check=lambda:verify_enumeration_result(g,out,budget=sb,output_limit=intent.output_limit,degeneracy=degeneracy,pivoting=True)
            new_check=lambda ab:audit_enumeration_result(g,out,solver_budget=sb,audit_budget=ab,output_limit=intent.output_limit,degeneracy=degeneracy,pivoting=True)
    else:
        if purpose=='kplex_hypothesis':
            args={'k':intent.k};search_fn=max_kplex;op='max_kplex'
        else:
            args={'numerator':intent.numerator,'denominator':intent.denominator};search_fn=max_quasiclique;op='max_quasiclique'
        if intent.solver=='pruned':
            out=relaxed_core_max(g,sb,**args);search=out.search
            old_check=lambda:verify_relaxed_core(g,out,budget=sb,**args)
            new_check=lambda ab:audit_relaxed_core(g,out,solver_budget=sb,audit_budget=ab,**args)
        else:
            out=search_fn(g,sb,**args);search=out
            old_check=lambda:verify_search_result(g,out,budget=sb,operator=op,**args)
            new_check=lambda ab:audit_search_result(g,out,operator=op,solver_budget=sb,audit_budget=ab,**args)
    work=replace(work,search=search.work)
    if audit_mode=='legacy_shape':
        ok=old_check();work=replace(work,witness_audit_work=reserve)
        cert=bool(ok and intent.solver=='independent_certificate' and out.independently_certified)
    else:
        # Unspent solver allocation flows to the audit, but the original
        # solver budget is pinned in the receipt (not rewritten to actual work).
        audit_receipt=new_check(cap-work.total)
        ok=audit_receipt.ok;work=replace(work,witness_audit_work=audit_receipt.work)
        cert=bool(ok and audit_receipt.independently_certified)
    if not ok:return finish('refused_or_unresolved','witness_audit:'+('legacy_refusal' if audit_receipt is None else audit_receipt.reason))
    # Relaxed structures remain hypotheses even when search is mathematically exact.
    return finish('hypothesis' if purpose.endswith('_hypothesis') else 'compatibility_witness',search.status,out,cert)
