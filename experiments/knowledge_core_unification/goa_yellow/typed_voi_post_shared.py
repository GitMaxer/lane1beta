"""Detached exact narrow post-read with same-current declaration reuse only.

Fresh current grammar/shape guard, one full actual catalog issue and
independent declaration selection shared across three explicit typed h
subjects. Each gets original _flat extraction/current verifier/endpoint proof
independently. No shared facts/proofs/answers, no cross-call token/identity,
no provider execution or native/write authority.
"""
from dataclasses import dataclass,replace
try:
    from .typed_voi_post_bound import (PIN_WORK,ISSUE_WORK,WALK_WORK,SELECTION_WORK,MATERIAL_WORK,ADMISSION_WORK,FLAT_GRANT,FLAT_WORK_UPPER,EXTRACTION_UPPER,VERIFICATION_UPPER,REASON_UPPER,MENU_GRANT,GUARD_GRANT,BATCH_FINAL_GRANT,ACTION_QUOTE)
    from .typed_voi_advisory import (_Ledger,_Stop,_Refuse,_grammar,_slot,_name,_question_menu)
    from .hkb_direct import HKBReadBinding,_binding_current
    from .law_catalog import caller_catalog_pin,CatalogBudget,issue_law_catalog,verify_selection_scan
    from .logical_orchestration import LogicalTask,LogicalRead,FlatCertificate,_flat
    from .samecall_logical_reuse import _walk
    from .proofs import Query
except ImportError:
    from typed_voi_post_bound import (PIN_WORK,ISSUE_WORK,WALK_WORK,SELECTION_WORK,MATERIAL_WORK,ADMISSION_WORK,FLAT_GRANT,FLAT_WORK_UPPER,EXTRACTION_UPPER,VERIFICATION_UPPER,REASON_UPPER,MENU_GRANT,GUARD_GRANT,BATCH_FINAL_GRANT,ACTION_QUOTE)
    from typed_voi_advisory import (_Ledger,_Stop,_Refuse,_grammar,_slot,_name,_question_menu)
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,CatalogBudget,issue_law_catalog,verify_selection_scan
    from experiments.knowledge_core_unification.goa_yellow.logical_orchestration import LogicalTask,LogicalRead,FlatCertificate,_flat
    from experiments.knowledge_core_unification.goa_yellow.samecall_logical_reuse import _walk
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query
SUBJECT_CHECK_GRANT=4
PER_SUBJECT_GRANT=SUBJECT_CHECK_GRANT+FLAT_GRANT+MENU_GRANT #237
SHARED_POST_RESERVE=GUARD_GRANT+ADMISSION_WORK+3*PER_SUBJECT_GRANT+BATCH_FINAL_GRANT #1317
SHARED_ACTION_RESERVE=ACTION_QUOTE+SHARED_POST_RESERVE #1334

@dataclass(frozen=True)
class SharedPostCost:
    shape_guard:int=0
    shared_declaration:int=0
    subject_checks:int=0
    logical:int=0
    menu:int=0
    final:int=0
    @property
    def work(self):return sum(vars(self).values())

@dataclass(frozen=True)
class SharedTypedPostRead:
    status:str
    reason:str
    owner:str|None
    generation:str|None
    context:str|None
    scope_version:str|None
    results:tuple
    cost:SharedPostCost
    budget:int
    shape_checked:bool=False
    qualified:bool=False
    conditional_only:bool=True
    external_action_performed:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False
    source_authority:bool=False
    native_authority:bool=False
    production_admitted:bool=False
    @property
    def work(self):return self.cost.work

def read_typed_post_shared(binding,world,*,owner,context,laws,queries,budget):
    """Same-current internal declaration reuse, no external admission object.

    Results preserve original primary FlatCertificate semantics and exact
    current proofs. LogicalRead.admission_work=0 is *not* full cold cost;
    shared declaration/subject/guard/menu/final work charged to parent.
    No successful future shape guarantee for arbitrary provider outcomes.
    """
    if type(budget) is not int or not 0<=budget<=32768:raise ValueError('bounded post work budget required')
    cost={k:0 for k in vars(SharedPostCost())};labels=(None,None,None,None);shape=False
    def finish(status,reason,results=()):
        z=SharedTypedPostRead(status,reason,*labels,results,SharedPostCost(**cost),budget,shape,bool(results))
        assert z.work<=budget
        return z
    if budget<SHARED_POST_RESERVE:return finish('deferred','shared_post_reserve_unavailable')
    m=_Ledger(GUARD_GRANT);cap0=CatalogBudget()
    try:
        # Same proven bounded shape guard as non-shared reference.
        if type(binding) is not HKBReadBinding or type(world) is not binding.map_type or not _name(owner) or not _name(context) or type(laws) is not tuple or len(laws)!=2 or type(queries) is not tuple or len(queries)!=3:
            return finish('refused','bounded_actual_typed_post_shape_required')
        try:pin,pc=caller_catalog_pin(binding,world,laws,owner=owner,context=context,budget=replace(cap0,max_work_units=PIN_WORK))
        except ValueError as ex:
            m.pay('catalog',PIN_WORK);raise _Stop('guard_caller_pin:'+str(ex))
        m.pay('catalog',pc);_grammar(binding,world,pin,laws,queries,m)
        labels=(owner,pin.generation,context,pin.scope_version)
        m.pay('admission',2);by={l.guard[1]:l for l in laws};expected=[]
        for q in queries:
            m.pay('admission',2)
            if _slot(binding,world,context,q.subject,'h',m,'independent_demand'):raise _Refuse('post_observed_head_outside_bound')
            g=_slot(binding,world,context,q.subject,'mode',m,'independent_demand')
            if not g:expected.append(());continue
            m.pay('admission');l=by[g[0].obj]
            first=_slot(binding,world,context,q.subject,l.path[0],m,'independent_demand')
            if not first:expected.append(());continue
            second=_slot(binding,world,context,first[0].obj,l.path[1],m,'independent_demand')
            expected.append(((second[0].obj,'conditional'),) if second else ())
        m.pay('admission',8)
        if not _binding_current(binding) or world.version!=pin.generation or world.scope_versions.get(context)!=pin.scope_version or any(world.scope_versions.get(k)!=v for l in laws for k,v in l.fit_versions):raise _Refuse('post_guard_current_pin_changed')
        cost['shape_guard']=m.work;shape=True
        # Predicate/catalog-scoped declaration authority, actual source/pin,
        # only internal this invocation. Independent original complete
        # selection scan once; each query separately current typed.
        try:
            issue=issue_law_catalog(binding,world,laws,pin,replace(cap0,max_work_units=ISSUE_WORK))
        except (ValueError,TypeError,KeyError,AttributeError) as ex:
            cost['shared_declaration']+=ISSUE_WORK;return finish('refused','shared_catalog_error:'+str(ex))
        if type(issue.work_units) is not int or not 0<=issue.work_units<=ISSUE_WORK:
            cost['shared_declaration']+=ISSUE_WORK;return finish('refused','shared_catalog_meter_invalid')
        cost['shared_declaration']+=issue.work_units
        if issue.catalog is None:return finish('deferred','shared_catalog:'+issue.reason)
        if issue.work_units!=ISSUE_WORK:return finish('refused','shared_catalog_meter_contract_changed')
        catalog=issue.catalog
        task=LogicalTask(pin,laws,queries[0])
        try:walk=_walk(catalog,binding,world,task,WALK_WORK,cap0)
        except (ValueError,TypeError,KeyError,AttributeError) as ex:
            cost['shared_declaration']+=WALK_WORK;return finish('refused','shared_walk_error:'+str(ex))
        if type(walk.work) is not int or not 0<=walk.work<=WALK_WORK:
            cost['shared_declaration']+=WALK_WORK;return finish('refused','shared_walk_meter_invalid')
        cost['shared_declaration']+=walk.work
        if walk.status!='acyclic' or walk.selection is None:return finish('deferred','shared_walk:'+walk.reason)
        if walk.work!=WALK_WORK:return finish('refused','shared_walk_meter_contract_changed')
        selection=walk.selection
        try:v=verify_selection_scan(binding,world,laws,pin,selection,expected_predicate='h',budget=replace(cap0,max_work_units=SELECTION_WORK))
        except (ValueError,TypeError,KeyError,AttributeError) as ex:
            cost['shared_declaration']+=SELECTION_WORK;return finish('refused','shared_selection_error:'+str(ex))
        if type(v.work_units) is not int or not 0<=v.work_units<=SELECTION_WORK:
            cost['shared_declaration']+=SELECTION_WORK;return finish('refused','shared_selection_meter_invalid')
        cost['shared_declaration']+=v.work_units
        if not v.ok:return finish('refused','shared_selection:'+v.reason)
        if v.work_units!=SELECTION_WORK:return finish('refused','shared_selection_meter_contract_changed')
        fee=2+sum(3+len(d.path)+len(d.sources)+len(d.fit_versions)+int(d.guard is not None) for d in selection.declarations)+len(selection.dependency_roles)
        if fee!=MATERIAL_WORK:return finish('refused','shared_materialization_meter_contract_changed')
        cost['shared_declaration']+=fee;selected=selection.materialize(binding)
        if len(selected)!=2 or selection.dependency_depth!=1 or any(l.head!='h' or l.guard is None or l.guard[0]=='h' for l in selected):return finish('refused','shared_declaration_not_exact_flat')
        results=[]
        for q,truth in zip(queries,expected):
            cost['subject_checks']+=SUBJECT_CHECK_GRANT
            if (catalog._world is not world or catalog._binding is not binding or catalog.pin is not pin or not _binding_current(binding) or world.version!=pin.generation or world.scope_versions.get(context)!=pin.scope_version or world.entities.get(q.subject)!=world.schema['h'].domain):
                return finish('refused','shared_subject_current_pin_mismatch')
            t=LogicalTask(pin,laws,q)
            try:status,reason,vals,c,work=_flat(binding,world,t,selection,selected,FLAT_GRANT)
            except (ValueError,TypeError,KeyError,AttributeError) as ex:
                cost['logical']+=FLAT_GRANT;return finish('refused','shared_flat_error:'+str(ex))
            if type(work) is not int or not 0<=work<=FLAT_GRANT:
                cost['logical']+=FLAT_GRANT;return finish('refused','shared_flat_meter_invalid')
            cost['logical']+=work
            if c is None:return finish('deferred','shared_flat_unqualified:'+reason)
            if type(c) is not FlatCertificate or status not in ('unknown','conditional_derived') or not c.independent_set_checked or not c.verification.ok or not c.verification.independently_closed or not c.extraction.complete or c.selection.pin!=pin or not c.selection.complete or len(c.selection.declarations)!=2 or vals!=truth or c.values!=truth:
                return finish('refused','shared_flat_current_shape_mismatch')
            if work>FLAT_WORK_UPPER or c.extraction.work_units>EXTRACTION_UPPER or c.verification.work_units>VERIFICATION_UPPER or c.proof.work>REASON_UPPER:
                return finish('refused','shared_flat_meter_contract_changed')
            r=LogicalRead(t.intent,status,reason,'flat',vals,c,True,None,0,work,0,FLAT_GRANT)
            qm=_Ledger(MENU_GRANT)
            try:_question_menu(binding,world,pin,r,qm)
            except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
                cost['menu']+=qm.work;return finish('refused','shared_post_menu:'+str(ex))
            cost['menu']+=qm.work;results.append(r)
        cost['final']+=BATCH_FINAL_GRANT
        if not _binding_current(binding) or world.version!=pin.generation or world.scope_versions.get(context)!=pin.scope_version or any(world.scope_versions.get(k)!=v for l in laws for k,v in l.fit_versions):return finish('refused','shared_post_batch_current_pin_changed')
        return finish('qualified','all_three_separate_current_flat_certificates_shared_declaration',tuple(results))
    except _Stop as ex:
        cost['shape_guard']=m.work;return finish('deferred','post_shape:'+str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        cost['shape_guard']=m.work;return finish('refused','post_shape:'+str(ex))
