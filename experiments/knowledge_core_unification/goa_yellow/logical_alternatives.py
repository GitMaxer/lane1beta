"""Complete selected external 64D candidate batch -> independent logical reads.

No entity/source identity from coordinates. Each retained subject gets its
own same-current verified caller-complete logical task. A shared endpoint set
is at most conditional over the complete explicitly selected batch, never
truth, global coverage, native authority or a new HKB observation.
"""
from dataclasses import dataclass
try:
    from .navigation_read import NavigationIntent,CandidateEvidence
    from .navigation_screen import read_screened_navigation,_identity
    from .extraction import NavigationBatch
    from .law_catalog import CatalogPin
    from .proofs import Query,MAX_WORK
    from .logical_orchestration import LogicalTask
    from .samecall_logical_reuse import orchestrate_reused
    from .hkb_direct import HKBReadBinding,_binding_current
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.navigation_read import NavigationIntent,CandidateEvidence
    from experiments.knowledge_core_unification.goa_yellow.navigation_screen import read_screened_navigation,_identity
    from experiments.knowledge_core_unification.goa_yellow.extraction import NavigationBatch
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import CatalogPin
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query,MAX_WORK
    from logical_orchestration import LogicalTask
    from samecall_logical_reuse import orchestrate_reused
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current

POLICIES=('explicit_equal','sequential','fair','observed_first','observed_fair')

@dataclass(frozen=True)
class LogicalAlternativeTask:
    navigation:NavigationIntent
    pin:CatalogPin
    laws:tuple
    # No filtered-object/source closure, which would hide competing values.
    intent:str='complete_conditional_closure'
    def __post_init__(self):
        if type(self.navigation) is not NavigationIntent or type(self.pin) is not CatalogPin or type(self.laws) is not tuple or self.intent not in ('complete_conditional_closure','observed_fact_only') or self.navigation.source_group is not None or self.navigation.object is not None:raise ValueError('explicit unfiltered current selected-batch logical intent required')
        q=self.navigation.request;p=self.pin
        if (q.owner,q.generation,q.context,q.expected_scope_version)!=(p.owner,p.generation,p.context,p.scope_version):raise ValueError('current catalog and external batch scope differ')

@dataclass(frozen=True)
class LogicalAlternative:
    subject:str
    zone:int
    score:float
    status:str
    reason:str
    values:tuple
    head_observations:tuple
    logical_read:object|None
    logical_work:int
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class LogicalAlternatives:
    status:str
    reason:str
    navigation:object|None
    alternatives:tuple[LogicalAlternative,...]
    selected_batch_complete:bool
    every_candidate_qualified:bool
    invariant_conditional_values:tuple
    policy:str
    navigation_work:int
    dispatch_work:int
    logical_work:int
    aggregate_work:int
    budget:int
    identity_verified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work(self):return self.navigation_work+self.dispatch_work+self.logical_work+self.aggregate_work


def read_logical_alternatives(binding,world,task,navigation,*,budget,policy='fair'):
    """One actual public navigation verification, separate exact logical reads.

    Candidate order policies affect only allocation; semantic outcome always
    independently qualified. No retries on unqualified/stale result. All
    retained candidates remain in ranked order, even if not attempted.
    """
    if type(task) is not LogicalAlternativeTask or type(navigation) is not NavigationBatch or type(budget) is not int or not 0<=budget<=MAX_WORK or policy not in POLICIES:raise ValueError('explicit selected-batch logical task and bounded policy required')
    n=task.navigation;q=n.request;p=task.pin;nav=None;nw=dw=lw=aw=0;reserve=0
    def finish(status,why,alternatives=(),complete=False,qualified=False,invariant=()):
        nonlocal aw,reserve,nav
        if reserve:
            aw+=reserve;reserve=0
            if not _identity(binding,world,q,navigation,p.scope_version):status,why,alternatives,complete,qualified,invariant='refused','final_current_pin_mismatch',(),False,False,();nav=None
        r=LogicalAlternatives(status,why,nav,tuple(alternatives),complete,qualified,tuple(invariant),policy,nw,dw,lw,aw,budget)
        if r.work>budget:raise AssertionError('pooled selected logical cap exceeded')
        return r
    if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type or not _identity(binding,world,q,navigation,p.scope_version):return finish('refused','foreign_or_stale_current_batch')
    # Exact current final identity reserve plus one bounded output slot per
    # retained candidate, including candidates for which no budget remains.
    reserve=4+2*n.max_seeds
    if reserve>budget:reserve=0;return finish('unresolved','final_pin_and_alternative_reserve')
    nav=read_screened_navigation(binding,world,n,navigation,budget=budget-reserve,method='exact');nw=nav.work_units
    if not nav.verified_candidate_set or not nav.read.selected_batch_complete or len(nav.read.alternatives)!=nav.qualified_subjects:
        return finish('unresolved','complete_independently_verified_selected_batch_required')
    if not nav.read.alternatives:return finish('unresolved','empty_selected_batch')
    alts=nav.read.alternatives;k=len(alts)
    if any(type(x) is not CandidateEvidence for x in alts) or len({x.subject for x in alts})!=k:return finish('refused','invalid_selected_candidate_inventory')
    initial=budget-reserve-nw;room=initial;results={};out=[]
    # Rank order from verified external cue is maintained in final output;
    # observed-first uses only actual pre-existing root slot receipt status
    # as a resource heuristic, not logical evidence/identity selection.
    overhead=2+k*(1+k.bit_length()) if policy.startswith('observed') else 2+k
    if overhead<=room:
        room-=overhead;dw+=overhead
        order=tuple(sorted(range(k),key=lambda i:(alts[i].status!='observed_alternative',i))) if policy.startswith('observed') else tuple(range(k))
        equal=room//k
        for j,i in enumerate(order):
            if room<4:break
            # Reserve charge for query construction, dispatch metadata and
            # per-answer endpoint materialization/aggregate comparison.
            room-=4;dw+=4
            if policy=='explicit_equal':offer=min(room,equal)
            elif policy in ('fair','observed_fair'):offer=room//(k-j)
            else:offer=room
            if offer<=0:continue
            hit=alts[i];lt=LogicalTask(p,task.laws,Query(hit.subject,q.roles[0]),task.intent,'none')
            r=orchestrate_reused(binding,world,lt,budget=offer)
            if r.work>offer or r.execution_permitted or r.write_permitted:raise AssertionError('logical alternative cap/authority violation')
            room-=r.work;lw+=r.work
            if not _identity(binding,world,q,navigation,p.scope_version):return finish('refused','current_batch_changed_during_logical_read')
            # Provenance and full read retained only for an individually
            # qualified answer. No unqualified witness values exposed.
            if r.primary_qualified:
                fee=1+len(r.values)*(1+len(r.values).bit_length())
                if fee<=room:
                    room-=fee;aw+=fee;results[i]=LogicalAlternative(hit.subject,hit.zone,hit.score,r.status,r.reason,r.values,hit.observations,r,r.work)
                else:results[i]=LogicalAlternative(hit.subject,hit.zone,hit.score,'unqualified','aggregate_value_budget',(),hit.observations,None,r.work)
            else:
                results[i]=LogicalAlternative(hit.subject,hit.zone,hit.score,'unqualified',r.reason,(),hit.observations,None,r.work)
                # Same full catalog authority applies to every candidate; a
                # definitive invalid/stale declaration is not retried on
                # neighboring subjects. Subject-specific type/slot refusal
                # still permits independently valid alternatives.
                if r.reason in ('catalog_cardinality_mismatch','catalog_digest_mismatch','stale_or_invalid_catalog_pin','duplicate_law_key','stale_reachable_law','foreign_or_stale_snapshot','foreign_or_stale_catalog') or r.reason.startswith('catalog_selection:stale'):break
    for i,hit in enumerate(alts):out.append(results.get(i,LogicalAlternative(hit.subject,hit.zone,hit.score,'not_attempted','pooled_budget',(),hit.observations,None,0)))
    qualified=all(x.logical_read is not None and x.logical_read.primary_qualified for x in out)
    positive=all(x.status in ('fact','conditional_derived','observed_slot_observed') and x.values for x in out)
    if not qualified:return finish('alternatives_incomplete','at_least_one_logical_candidate_unqualified',out,True,False)
    if not positive:return finish('ambiguous_or_unresolved','conflict_or_open_world_unknown_in_selected_batch',out,True,True)
    if len(out)==1:return finish('single_candidate_conditional','external_navigation_not_identity',out,True,True)
    # Charge exact endpoint-set projection/comparisons before computing it.
    need=sum(len(x.values)*(1+len(x.values).bit_length())+1 for x in out)
    if need>room:return finish('alternatives_incomplete','invariant_comparison_budget',out,True,True)
    aw+=need
    first=tuple(sorted({v for v,_ in out[0].values}))
    same=all(tuple(sorted({v for v,_ in x.values}))==first for x in out)
    if same:return finish('invariant_conditional_over_selected','same_complete_endpoint_set_only_external_batch_identity_unknown',out,True,True,first)
    return finish('ambiguous_conditional_alternatives','distinct_endpoint_sets',out,True,True)
