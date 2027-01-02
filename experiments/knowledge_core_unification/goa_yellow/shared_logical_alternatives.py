"""Same-call shared immutable declaration authorization, independent candidates.

Only complete externally supplied/independently verified selected batch.
Shared work is catalog declarations and predicate dependency eligibility,
never HKB observation slots, geometry, proof state, frontier or answer values.
Each candidate gets fresh exact current qualified logical read and independent
final verifier; no public cached catalog/state/receipt acceptance path.
"""
from dataclasses import dataclass
try:
    from .logical_alternatives import LogicalAlternativeTask,LogicalAlternative,LogicalAlternatives
    from .navigation_read import CandidateEvidence
    from .navigation_screen import read_screened_navigation,_identity
    from .extraction import NavigationBatch
    from .hkb_direct import HKBReadBinding,_binding_current
    from .law_catalog import CatalogBudget,issue_law_catalog,verify_selection_scan
    from .proofs import Query,MAX_WORK
    from .logical_orchestration import LogicalTask,LogicalRead,_fact,_flat,_nested
    from .samecall_logical_reuse import _walk,_run_recursive
    from .recursive_reasoning import _Refuse,_actual_local_types,_canonical_local_role
except ImportError:
    from logical_alternatives import LogicalAlternativeTask,LogicalAlternative,LogicalAlternatives
    from experiments.knowledge_core_unification.goa_yellow.navigation_read import CandidateEvidence
    from experiments.knowledge_core_unification.goa_yellow.navigation_screen import read_screened_navigation,_identity
    from experiments.knowledge_core_unification.goa_yellow.extraction import NavigationBatch
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import CatalogBudget,issue_law_catalog,verify_selection_scan
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query,MAX_WORK
    from logical_orchestration import LogicalTask,LogicalRead,_fact,_flat,_nested
    from samecall_logical_reuse import _walk,_run_recursive
    from experiments.knowledge_core_unification.goa_yellow.recursive_reasoning import _Refuse,_actual_local_types,_canonical_local_role
from dataclasses import replace

SHARED_POLICIES=('shared_sequential','shared_fair')
_ISSUER=object()

@dataclass(frozen=True)
class SharedLogicalAlternatives(LogicalAlternatives):
    declaration_work:int=0
    @property
    def work(self):return super().work+self.declaration_work

@dataclass(frozen=True)
class _SharedDeclaration:
    catalog:object
    walk:object|None
    selected:tuple
    operator:str
    status:str
    reason:str
    work:int


def _prepare(binding,world,task,alts,cap):
    """Only called from public same-call owner path; no imported catalog."""
    cb=CatalogBudget();p=task.pin;role=task.navigation.request.roles[0];work=0
    def finish(status,why,catalog=None,walk=None,selected=(),operator='none'):
        return _SharedDeclaration(catalog,walk,selected,operator,status,why,work)
    issued=issue_law_catalog(binding,world,task.laws,p,replace(cb,max_work_units=min(cb.max_work_units,cap)));work+=issued.work_units
    if issued.catalog is None:return finish('unqualified',issued.reason)
    catalog=issued.catalog
    if task.intent=='observed_fact_only':return finish('admitted','observed_only_shared_catalog',catalog,operator='observation')
    # Dependency eligibility is subject independent once the query role is
    # typed. Choose any *typed* retained candidate only for walk's existing
    # query type check; no identity or semantic selection. All alternatives
    # remain in original rank order and get independent current type check.
    if len(alts)+1>cap-work:return finish('unqualified','representative_type_budget')
    work+=len(alts)+1
    try:role_type,_=_actual_local_types(world);r=_canonical_local_role(world,role,role_type)
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return finish('unqualified',str(ex))
    if r is None:return finish('unqualified','unknown_query_role')
    rep=next((x.subject for x in alts if world.entities.get(x.subject)==r.domain),None)
    if rep is None:return finish('unqualified','no_typed_candidate')
    lt=LogicalTask(p,task.laws,Query(rep,role),task.intent,'none');walk=_walk(catalog,binding,world,lt,cap-work,cb);work+=walk.work
    if walk.status=='cycle':return finish('admitted','same_current_shared_recursive_declarations',catalog,walk,operator='recursive')
    if walk.status!='acyclic':return finish('unqualified',walk.reason)
    selection=walk.selection
    if not selection.declarations:return finish('admitted','empty_current_relevant_declarations',catalog,walk,operator='observation')
    # Raw independent declaration selection is predicate/catalog scoped, not
    # observation or subject proof; verify it once on full original laws.
    v=verify_selection_scan(binding,world,task.laws,p,selection,expected_predicate=role,budget=replace(cb,max_work_units=min(cb.max_work_units,cap-work)));work+=v.work_units
    if not v.ok:return finish('unqualified','catalog_selection:'+v.reason)
    fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selection.declarations)+len(selection.dependency_roles)
    if fee>cap-work:return finish('unqualified','catalog_materialization_budget')
    work+=fee;selected=selection.materialize(binding)
    flat=selection.dependency_depth<=1 and all(l.head==role and (l.guard is None or l.guard[0]!=role) for l in selected)
    return finish('admitted','same_current_shared_acyclic_declarations',catalog,walk,selected,'flat' if flat else 'nested')


def _read_one(issuer,binding,world,task,subject,admission,cap):
    if issuer is not _ISSUER or admission.status!='admitted':raise ValueError('same-call private declaration authority required')
    p=task.pin;role=task.navigation.request.roles[0];cost=0;op=admission.operator
    def finish(status,why,vals=(),primary=None):
        r=LogicalRead(task.intent,status,why,op,vals,primary,primary is not None,None,0,cost,0,cap)
        if r.work>cap:raise AssertionError('shared candidate work exceeds cap')
        return r
    if cap<4:return finish('unqualified','current_candidate_admission_budget')
    cost=4
    if (admission.catalog._world is not world or admission.catalog._binding is not binding or admission.catalog.pin is not p or not _binding_current(binding) or world.version!=p.generation or world.scope_versions.get(p.context,'')!=p.scope_version):return finish('unqualified','foreign_or_stale_shared_declaration')
    try:role_type,_=_actual_local_types(world);r=_canonical_local_role(world,role,role_type)
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return finish('unqualified',str(ex))
    if r is None or world.entities.get(subject)!=r.domain:return finish('unqualified','ill_typed_query')
    lt=LogicalTask(p,task.laws,Query(subject,role),task.intent,'none');room=cap-cost
    if op=='observation':
        status,why,vals,primary,work=_fact(binding,world,lt,admission.catalog,room,task.intent=='complete_conditional_closure');cost+=work
    elif op=='flat':
        status,why,vals,primary,work=_flat(binding,world,lt,admission.walk.selection,admission.selected,room);cost+=work
    elif op=='nested':
        status,why,vals,primary,work=_nested(world,lt,admission.walk.selection,admission.selected,room);cost+=work
    elif op=='recursive':
        # Fresh private engine, no candidate facts/proofs shared. Original
        # independent full current verifier still uses actual original laws.
        z=_run_recursive(binding,world,lt,admission.walk,room,CatalogBudget());cost+=z.work
        if not z.complete or z.result is None:return finish('unqualified',z.reason)
        x=z.result;fee=1+len(x.values)*(1+len(x.values).bit_length())
        if fee>cap-cost:return finish('unqualified','output_materialization_budget')
        cost+=fee
        vals=tuple(sorted((v,'observed' if x.nodes[i].kind=='observed' else 'conditional') for v,i in x.values)) if z.operator=='generic' else tuple(sorted((v.object,'observed' if v.status=='observed' else 'conditional') for v in x.values))
        status,why,primary=x.status,'independent_recursive_portfolio_shared_current_declarations',z
    else:raise AssertionError('unknown private logical route')
    if world.version!=p.generation or world.scope_versions.get(p.context,'')!=p.scope_version:return finish('unqualified','snapshot_changed')
    # Each returned primary explicitly has its own proof or raw current
    # observation verification. Shared allowance is separately charged in
    # parent; its declaration admission is not a standalone cold cost.
    return finish(status,why,vals,primary)


def read_shared_logical_alternatives(binding,world,task,navigation,*,budget,policy='shared_sequential'):
    if type(task) is not LogicalAlternativeTask or type(navigation) is not NavigationBatch or type(budget) is not int or not 0<=budget<=MAX_WORK or policy not in SHARED_POLICIES:raise ValueError('explicit current selected batch/pooled budget required')
    n=task.navigation;q=n.request;p=task.pin;nav=None;nw=dw=lw=aw=cw=0;reserve=0
    def finish(status,why,alternatives=(),complete=False,qualified=False,invariant=()):
        nonlocal reserve,aw,nav
        if reserve:
            aw+=reserve;reserve=0
            if not _identity(binding,world,q,navigation,p.scope_version):status,why,alternatives,complete,qualified,invariant='refused','final_current_pin_mismatch',(),False,False,();nav=None
        r=SharedLogicalAlternatives(status,why,nav,tuple(alternatives),complete,qualified,tuple(invariant),policy,nw,dw,lw,aw,budget,declaration_work=cw)
        if r.work>budget:raise AssertionError('shared selected logical pooled cap exceeded')
        return r
    if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type or not _identity(binding,world,q,navigation,p.scope_version):return finish('refused','foreign_or_stale_current_batch')
    reserve=4+2*n.max_seeds
    if reserve>budget:reserve=0;return finish('unresolved','final_pin_and_alternative_reserve')
    nav=read_screened_navigation(binding,world,n,navigation,budget=budget-reserve,method='exact');nw=nav.work_units
    if not nav.verified_candidate_set or not nav.read.selected_batch_complete or len(nav.read.alternatives)!=nav.qualified_subjects:return finish('unresolved','complete_independently_verified_selected_batch_required')
    if not nav.read.alternatives:return finish('unresolved','empty_selected_batch')
    alts=nav.read.alternatives;k=len(alts)
    if any(type(x) is not CandidateEvidence for x in alts) or len({x.subject for x in alts})!=k:return finish('refused','invalid_selected_candidate_inventory')
    room=budget-reserve-nw;results={};out=[]
    ad=_prepare(binding,world,task,alts,room);cw=ad.work;room-=cw
    if ad.status!='admitted':
        return finish('alternatives_incomplete','shared_declaration:'+ad.reason,tuple(LogicalAlternative(x.subject,x.zone,x.score,'not_attempted',ad.reason,(),x.observations,None,0) for x in alts),True,False)
    overhead=2+k
    if overhead<=room:
        room-=overhead;dw+=overhead
        for i,hit in enumerate(alts):
            if room<4:break
            room-=4;dw+=4;offer=room//(k-i) if policy=='shared_fair' else room
            if offer<=0:continue
            r=_read_one(_ISSUER,binding,world,task,hit.subject,ad,offer)
            if r.work>offer or r.execution_permitted or r.write_permitted:raise AssertionError('individual shared logical cap/authority violation')
            room-=r.work;lw+=r.work
            if not _identity(binding,world,q,navigation,p.scope_version):return finish('refused','current_batch_changed_during_logical_read')
            if r.primary_qualified:
                fee=1+len(r.values)*(1+len(r.values).bit_length())
                if fee<=room:
                    room-=fee;aw+=fee;results[i]=LogicalAlternative(hit.subject,hit.zone,hit.score,r.status,r.reason,r.values,hit.observations,r,r.work)
                else:results[i]=LogicalAlternative(hit.subject,hit.zone,hit.score,'unqualified','aggregate_value_budget',(),hit.observations,None,r.work)
            else:results[i]=LogicalAlternative(hit.subject,hit.zone,hit.score,'unqualified',r.reason,(),hit.observations,None,r.work)
    for i,hit in enumerate(alts):out.append(results.get(i,LogicalAlternative(hit.subject,hit.zone,hit.score,'not_attempted','pooled_budget',(),hit.observations,None,0)))
    qualified=all(x.logical_read is not None and x.logical_read.primary_qualified for x in out)
    positive=all(x.status in ('fact','conditional_derived','observed_slot_observed') and x.values for x in out)
    if not qualified:return finish('alternatives_incomplete','at_least_one_logical_candidate_unqualified',out,True,False)
    if not positive:return finish('ambiguous_or_unresolved','conflict_or_open_world_unknown_in_selected_batch',out,True,True)
    if len(out)==1:return finish('single_candidate_conditional','external_navigation_not_identity',out,True,True)
    need=sum(len(x.values)*(1+len(x.values).bit_length())+1 for x in out)
    if need>room:return finish('alternatives_incomplete','invariant_comparison_budget',out,True,True)
    aw+=need;first=tuple(sorted({v for v,_ in out[0].values}))
    if all(tuple(sorted({v for v,_ in x.values}))==first for x in out):return finish('invariant_conditional_over_selected','same_complete_endpoint_set_only_external_batch_identity_unknown',out,True,True,first)
    return finish('ambiguous_conditional_alternatives','distinct_endpoint_sets',out,True,True)
