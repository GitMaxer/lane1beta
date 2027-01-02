"""GY04 explicit cognitive operator menu (detached, read-only).

The declared task intent decides the admissible *kind* of result. No learned
router may turn a relaxed cohesion hypothesis into a fact or a native action.
HKB remains the only facts/typed-lifetime authority. Navigation is an optional
existing 64D owner batch, not a second geometry. All graph work is query-local.
"""
from dataclasses import dataclass, replace
from typing import Any
from .adaptive_routing import resource_cap
from .extraction import (ExtractionBudget, GraphRequest, NavigationBatch,
                         extract_view, verify_current_view, StaleSnapshot)
from .fact_compatibility import fact_graph
from .operators import (max_clique, maximal_cliques, max_kplex, max_quasiclique,
                        verify_search_result, verify_enumeration_result)
from .hybrid_clique import hybrid_max_clique, verify_hybrid_result
from .root_certificate import root_certificate_max_clique, verify_root_certificate
from .component_clique import component_maximal_cliques, verify_component_enumeration
from .relaxed_core import relaxed_core_max, verify_relaxed_core
from .path_read import read_path
from .proofs import Query
from .hkb_direct import HKBReadBinding, DirectBudget, direct_hkb_read


@dataclass(frozen=True)
class ResourceHint:
    """Explicit caller hint, not an authenticated native chemistry receipt."""
    owner: str
    generation: str
    atp_q8: int
    ado_q8: int

    def limit(self,base:int,owner:str,generation:str):
        if self.owner!=owner or self.generation!=generation:
            raise ValueError('foreign or stale resource hint')
        return resource_cap(base,atp_q8=self.atp_q8,ado_q8=self.ado_q8)


@dataclass(frozen=True)
class RelationIntent:
    owner: str
    generation: str
    context: str
    query: Query
    laws: tuple=()
    audit_laws: bool=False
    mode: str='strict_path'

    def __post_init__(self):
        if self.mode not in ('strict_path','hkb_visible') or type(self.audit_laws) is not bool:
            raise ValueError('invalid relation mode')
        if self.mode=='hkb_visible' and (not self.laws or self.query.object is not None):
            raise ValueError('upstream HKB read requires declared laws and unfiltered head')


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
            'maximal_compatibility':{'pivot','degeneracy_pivot','component'},
            'kplex_hypothesis':{'reference','pruned'},
            'quasiclique_hypothesis':{'reference','pruned'}}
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


@dataclass(frozen=True)
class GraphWork:
    extraction: int=0
    verification: int=0
    record_pair: int=0
    graph_build_reserved: int=0
    search: int=0
    witness_audit_reserved: int=0

    @property
    def total(self):return sum(vars(self).values())


@dataclass(frozen=True)
class CognitiveResult:
    purpose: str
    owner: str
    generation: str
    context: str
    base_budget: int
    effective_budget: int
    status: str
    reason: str
    result: Any=None
    view_digest: str|None=None
    work: GraphWork|None=None
    relation_work: int=0
    independently_certified: bool=False
    # No GOA result can directly create knowledge or authorize physical readout.
    execution_permitted: bool=False
    query_view: Any=None
    pair_evidence: Any=None
    view_verification: Any=None
    cost_scope: str='pooled_declared'

    @property
    def charged(self):return self.relation_work if self.work is None else self.work.total


def _limit(cap):
    if type(cap) is not int or cap<0:raise ValueError('nonnegative work cap required')
    return cap


def _shape(cap):
    return ExtractionBudget(max_work_units=cap,max_candidates=min(128,cap),max_seeds=min(8,cap),
                            max_roles=min(16,cap),max_role_checks=cap,max_lookups=cap,max_rows=cap,
                            max_edges=min(128,cap),max_nodes=min(128,cap+1))


def dispatch(world, intent, *,budget:int, navigation:NavigationBatch|None=None,
             resources:ResourceHint|None=None,hkb_binding:HKBReadBinding|None=None) -> CognitiveResult:
    """One HKB query, explicit admissible result class, hard accounting cap.

    Search units and HKB pooled units are declared logical accounting units;
    Python graph construction and final witness audit are separately reserved
    conservatively by shape, not advertised as measured CPU time/ATP. Unused
    reservation is not refunded. Identical menu comparisons include this same
    reservation and never compare it with native physical work.
    """
    budget=_limit(budget)
    if isinstance(intent,RelationIntent):
        owner,generation,context=intent.owner,intent.generation,intent.context
        purpose='relation' if intent.laws else 'fact'
    elif isinstance(intent,GraphIntent):
        req=intent.request;owner,generation,context=req.owner,req.generation,req.context
        purpose=intent.purpose
    else:raise ValueError('explicit task intent required')
    if generation!=world.version:
        return CognitiveResult(purpose,owner,generation,context,budget,0,'refused','stale_generation')
    try:
        if resources is not None and not isinstance(resources,ResourceHint):
            raise ValueError('invalid resource hint type')
        cap=budget if resources is None else resources.limit(budget,owner,generation)
    except ValueError:
        return CognitiveResult(purpose,owner,generation,context,budget,0,'refused','invalid_resource_hint')
    if isinstance(intent,RelationIntent):
        if navigation is not None:raise ValueError('relation identity must be explicit, not inferred from navigation')
        if intent.mode=='hkb_visible':
            if not isinstance(hkb_binding,HKBReadBinding) or any(l.head!=intent.query.predicate for l in intent.laws):
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','missing_or_mismatched_upstream_binding',cost_scope='visible_hkb_only')
            try:
                r=direct_hkb_read(hkb_binding,world,intent.laws,context,intent.query.subject,
                                  DirectBudget(max_visible_units=cap),owner=owner,generation=generation,
                                  expected_scope_version=world.scope_versions.get(context,''))
            except (ValueError,TypeError,StaleSnapshot):
                return CognitiveResult(purpose,owner,generation,context,budget,cap,'refused','invalid_upstream_binding',cost_scope='visible_hkb_only')
            status='hkb_'+r.answer.status if r.answer is not None else r.status
            return CognitiveResult(purpose,owner,generation,context,budget,cap,status,r.reason,r,
                                   relation_work=r.cost.visible_units,cost_scope='visible_hkb_only')
        r=read_path(world,owner=owner,context=context,query=intent.query,laws=intent.laws,
                    budget=cap,audit_laws=intent.audit_laws,independent_plan=True)
        status=r.result.status if r.result is not None else 'unresolved'
        return CognitiveResult(purpose,owner,generation,context,budget,cap,status,r.stop,r,
                               relation_work=r.work_units)
    work=GraphWork();view=None;out=None;f=None;verified=None
    def finish(status,why,result=None,cert=False):
        if work.total>cap:raise AssertionError('graph menu exceeded declared cap')
        return CognitiveResult(purpose,owner,generation,context,budget,cap,status,why,result,
                               view.view_digest if view is not None else None,work,
                               independently_certified=cert,query_view=view,
                               pair_evidence=f,view_verification=verified)
    if cap==0:return finish('unresolved','resource_or_work_budget')
    if not world.scope_versions.get(context):return finish('unresolved','absent_current_scope')
    # Full local closed view prerequisite. An incomplete extraction could hide
    # a functional hard conflict, so even relaxed search must not consume it.
    eb=_shape(cap//3)
    if len(req.roles)>eb.max_roles or not eb.max_seeds:
        return finish('unresolved','insufficient_shape_budget')
    try:
        view=extract_view(world,req,eb,owner=owner,navigation=navigation)
    except StaleSnapshot:
        return finish('refused','stale_view_request')
    work=replace(work,extraction=view.cost.work_units)
    if not view.complete:return finish('unresolved','incomplete_current_view')
    vb=_shape(min(cap-work.total,cap//3+eb.max_work_units-work.extraction))
    verified=verify_current_view(world,view,vb,owner=owner)
    work=replace(work,verification=verified.work_units)
    if not verified.ok:return finish('refused_or_unresolved','current_view:'+verified.reason)
    n=len(view.edges)
    if not n:return finish('unresolved','no_current_fact_candidates')
    pairs=n*(n-1)//2
    # Charge all fact reference resolutions/pair checks and a fixed shape
    # reservation for graph validation/adjacency build before making the graph.
    pair_cap=n+pairs;build_reserve=3*n+4*pairs
    if pair_cap+build_reserve>cap-work.total:
        return finish('unresolved','pair_or_build_budget')
    f=fact_graph(world,scope=context,version=generation,scope_version=view.scope_version,
                 keys=(e.id for e in view.edges),budget=pair_cap)
    work=replace(work,record_pair=f.work,graph_build_reserved=build_reserve)
    if not f.complete or f.graph is None:return finish('unresolved','pair_budget')
    g=f.graph
    # Shape-based audit reserve is explicit and conservative. It is the same
    # for equal-objective variants; enumeration has bounded output inventory.
    one_audit=4*n*n+4*n+1
    audit=one_audit*intent.output_limit if purpose=='maximal_compatibility' else one_audit
    if audit>cap-work.total:return finish('unresolved','witness_audit_budget')
    work=replace(work,witness_audit_reserved=audit)
    sb=cap-work.total
    if purpose=='maximum_compatibility':
        if intent.solver=='static_color':
            out=hybrid_max_clique(g,sb,policy='always_color')
            search=out.search;ok=verify_hybrid_result(g,out,budget=sb,policy='always_color');cert=False
        elif intent.solver=='independent_certificate':
            out=root_certificate_max_clique(g,sb)
            search=out.search;ok=verify_root_certificate(g,out,budget=sb);cert=bool(ok and out.independently_certified)
        else:
            search=max_clique(g,sb,coloring=intent.solver=='reference_color');out=search
            ok=verify_search_result(g,search,budget=sb,operator='max_clique_color' if intent.solver=='reference_color' else 'max_clique_uncolored');cert=False
        work=replace(work,search=search.work)
        if not ok:return finish('refused','witness_verifier')
        return finish('compatibility_witness',search.status,out,cert)
    if purpose=='maximal_compatibility':
        if intent.solver=='component':
            out=component_maximal_cliques(g,sb,output_limit=intent.output_limit)
            ok=verify_component_enumeration(g,out,budget=sb,output_limit=intent.output_limit)
            search=out.result
        else:
            degeneracy=intent.solver=='degeneracy_pivot'
            out=maximal_cliques(g,sb,output_limit=intent.output_limit,degeneracy=degeneracy,pivoting=True)
            ok=verify_enumeration_result(g,out,budget=sb,output_limit=intent.output_limit,degeneracy=degeneracy,pivoting=True);search=out
        work=replace(work,search=search.work)
        if not ok:return finish('refused','witness_verifier')
        return finish('compatibility_witness',search.status,out)
    if purpose=='kplex_hypothesis':
        args={'k':intent.k};search_fn=max_kplex;operator='max_kplex'
    else:
        args={'numerator':intent.numerator,'denominator':intent.denominator};search_fn=max_quasiclique;operator='max_quasiclique'
    if intent.solver=='pruned':
        out=relaxed_core_max(g,sb,**args);search=out.search;ok=verify_relaxed_core(g,out,budget=sb,**args)
    else:
        out=search_fn(g,sb,**args);search=out;ok=verify_search_result(g,out,budget=sb,operator=operator,**args)
    work=replace(work,search=search.work)
    if not ok:return finish('refused','hypothesis_verifier')
    # Never promote relaxed witness regardless of completion or exact optimum.
    return finish('hypothesis',search.status,out)
