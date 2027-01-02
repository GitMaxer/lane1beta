"""Detached narrow post-observation budget certificate and safe current read.

The exact successful proof-grant bound applies only to the pinned two-law
functional day/night grammar, current demanded h missing, mode in day/night
or missing, at most one exact observed row per reached slot. Arbitrary future
first-hop target can expose unknown multiplicity; the pre-action reserve
guarantees bounded *attempt* only. Actual post-shape guard runs on immutable
current Map after external observation; no authority or partial count on
refusal, no hidden provider data, no HKB write or native execution.
"""
from dataclasses import dataclass,replace
try:
    from .typed_voi_advisory import (_Ledger,_Stop,_Refuse,_grammar,_slot,_name,_question_menu)
    from .hkb_direct import HKBReadBinding,_binding_current
    from .law_catalog import caller_catalog_pin,CatalogBudget
    from .logical_orchestration import LogicalTask,FlatCertificate
    from .samecall_logical_reuse import orchestrate_reused
    from .proofs import Query
except ImportError:
    from typed_voi_advisory import (_Ledger,_Stop,_Refuse,_grammar,_slot,_name,_question_menu)
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,CatalogBudget
    from experiments.knowledge_core_unification.goa_yellow.logical_orchestration import LogicalTask,FlatCertificate
    from experiments.knowledge_core_unification.goa_yellow.samecall_logical_reuse import orchestrate_reused
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query

# Audited logical-work bounds of exact pinned functions; not physical units.
PIN_WORK=80
ISSUE_WORK=103
WALK_WORK=53
SELECTION_WORK=145
MATERIAL_WORK=41
ADMISSION_WORK=ISSUE_WORK+WALK_WORK+SELECTION_WORK+MATERIAL_WORK #342
FLAT_FIXED=24
EXTRACTION_UPPER=44
VERIFICATION_UPPER=88
REASON_UPPER=32
UNION_UPPER=29
FLAT_WORK_UPPER=FLAT_FIXED+EXTRACTION_UPPER+VERIFICATION_UPPER+REASON_UPPER+UNION_UPPER #217
# Existing _flat reserves half for extraction/reason: max safe grant includes
# half-floor at every phase, not just measured maximum completed work.
FLAT_GRANT=max(FLAT_FIXED+2*EXTRACTION_UPPER,
               FLAT_FIXED+EXTRACTION_UPPER+VERIFICATION_UPPER,
               FLAT_FIXED+EXTRACTION_UPPER+VERIFICATION_UPPER+2*REASON_UPPER,
               FLAT_WORK_UPPER) #220
QUERY_PROOF_GRANT=PIN_WORK+ADMISSION_WORK+FLAT_GRANT #642
MENU_GRANT=13
QUERY_TOTAL_GRANT=QUERY_PROOF_GRANT+MENU_GRANT #655
# One fresh current guard caller pin80, typed grammar60, guard index2,
# 3*(dispatch2+h missing4+mode9+path select1+2*row9)=102, final pin8.
GUARD_GRANT=256 # exact successful upper252, failure path bounded by ledger
BATCH_FINAL_GRANT=8
POST_WORK_RESERVE=GUARD_GRANT+3*QUERY_TOTAL_GRANT+BATCH_FINAL_GRANT #2229
ACTION_QUOTE=17
ACTION_RESERVE=ACTION_QUOTE+POST_WORK_RESERVE #2246

@dataclass(frozen=True)
class PostCost:
    shape_guard:int=0
    catalog:int=0
    logical:int=0
    menu:int=0
    final:int=0
    @property
    def work(self):return sum(vars(self).values())

@dataclass(frozen=True)
class TypedPostRead:
    status:str
    reason:str
    owner:str|None
    generation:str|None
    context:str|None
    scope_version:str|None
    results:tuple
    cost:PostCost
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

def read_typed_post_bounded(binding,world,*,owner,context,laws,queries,budget):
    """Actual current read only, called after external observation.

    Does not authenticate a transition or provider execution. Caller must
    separately establish exact permitted external single insertion and fit
    stability, as in detached fixture. No external pin, receipt, outcome or
    caller-supplied shape booleans. Any current shape outside bound refused.
    """
    if type(budget) is not int or not 0<=budget<=32768:raise ValueError('bounded post work budget required')
    cost={k:0 for k in vars(PostCost())};labels=(None,None,None,None)
    shape=False
    def finish(status,reason,results=()):
        z=TypedPostRead(status,reason,*labels,results,PostCost(**cost),budget,shape,bool(results))
        assert z.work<=budget
        return z
    if budget<POST_WORK_RESERVE:return finish('deferred','post_reserve_unavailable')
    m=_Ledger(GUARD_GRANT)
    try:
        # Basic input shape before any catalog hashing; actual grammar checks
        # below after fresh current caller pin.
        if type(binding) is not HKBReadBinding or type(world) is not binding.map_type or not _name(owner) or not _name(context) or type(laws) is not tuple or len(laws)!=2 or type(queries) is not tuple or len(queries)!=3:
            return finish('refused','bounded_actual_typed_post_shape_required')
        try:pin,pc=caller_catalog_pin(binding,world,laws,owner=owner,context=context,budget=replace(CatalogBudget(),max_work_units=PIN_WORK))
        except ValueError as ex:
            m.pay('catalog',PIN_WORK);raise _Stop('guard_caller_pin:'+str(ex))
        m.pay('catalog',pc)
        _grammar(binding,world,pin,laws,queries,m)
        labels=(owner,pin.generation,context,pin.scope_version)
        # Exact preflight of actual demanded post slots independent of proof;
        # _slot charges 4 before lookup and 5 only for one exact row.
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
        results=[]
        for q,truth in zip(queries,expected):
            try:fresh,pc=caller_catalog_pin(binding,world,laws,owner=owner,context=context,budget=replace(CatalogBudget(),max_work_units=PIN_WORK))
            except ValueError as ex:
                cost['catalog']+=PIN_WORK;return finish('deferred','query_caller_pin:'+str(ex))
            cost['catalog']+=pc
            if fresh!=pin or pc!=PIN_WORK:return finish('refused','post_catalog_pin_mismatch')
            r=orchestrate_reused(binding,world,LogicalTask(fresh,laws,q),budget=QUERY_PROOF_GRANT-pc);cost['logical']+=r.work
            if not r.primary_qualified:return finish('deferred','post_proof_unqualified:'+r.reason)
            c=r.primary
            if r.operator!='flat' or type(c) is not FlatCertificate or r.status not in ('unknown','conditional_derived') or not c.independent_set_checked or not c.verification.ok or not c.verification.independently_closed or not c.extraction.complete or c.selection.pin!=fresh or not c.selection.complete or len(c.selection.declarations)!=2 or r.values!=truth or c.values!=truth or r.execution_permitted or r.write_permitted or r.diagnostic is not None:
                return finish('refused','post_proof_current_shape_mismatch')
            # Bound version is audited against exact original meter stages.
            if r.admission_work!=ADMISSION_WORK or r.primary_work>FLAT_WORK_UPPER or c.extraction.work_units>EXTRACTION_UPPER or c.verification.work_units>VERIFICATION_UPPER or c.proof.work>REASON_UPPER:
                return finish('refused','post_meter_contract_changed')
            qm=_Ledger(MENU_GRANT)
            try:_question_menu(binding,world,fresh,r,qm)
            except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
                cost['menu']+=qm.work;return finish('refused','post_menu:'+str(ex))
            cost['menu']+=qm.work;results.append(r)
        cost['final']+=BATCH_FINAL_GRANT
        if not _binding_current(binding) or world.version!=pin.generation or world.scope_versions.get(context)!=pin.scope_version or any(world.scope_versions.get(k)!=v for l in laws for k,v in l.fit_versions):return finish('refused','post_batch_current_pin_changed')
        return finish('qualified','all_three_current_conditional_reads_independently_verified',tuple(results))
    except _Stop as ex:
        cost['shape_guard']=m.work;return finish('deferred','post_shape:'+str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:
        cost['shape_guard']=m.work;return finish('refused','post_shape:'+str(ex))
