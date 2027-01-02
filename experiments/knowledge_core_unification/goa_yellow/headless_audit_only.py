"""Opt-in headless strict path rule audit that omits an intermediate observation receipt.

Actual current HKB binding and caller pin required. This is not a general
logical union, observed fact read, empirical support claim or default route.
The original read_path independent current path-plan verifier and proof
remain unchanged. Explicit caller must forgo intermediate direct diagnostics.
"""
from dataclasses import dataclass
try:
    from .path_read import read_path,PathRead
    from .proofs import Query
    from .hkb_direct import HKBReadBinding,_binding_current
    from .law_catalog import MAX_WORK
except ImportError:
    from experiments.knowledge_core_unification.goa_yellow.path_read import read_path,PathRead
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import HKBReadBinding,_binding_current
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import MAX_WORK

# Declared accounting: actual binding/map/current owner-scope admission,
# explicit request/role/law shape checks and independent final pin reserve.
# This is not CPU/ATP instrumentation.
ADMISSION_WORK=9
FINAL_PIN_WORK=2
WORK=ADMISSION_WORK+FINAL_PIN_WORK
MIN_BUDGET=92 # full 90-unit standard FAST probe plus two typed query checks

@dataclass(frozen=True)
class NonfunctionalAuditRead:
    status:str
    reason:str
    read:PathRead|None
    budget:int
    work_units:int
    admission_work:int
    final_pin_work:int
    final_current_pin_verified:bool
    intermediate_observation_omitted:bool
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

def read_headless_nonfunctional_rule_audit(binding,world,query,*,owner,generation,context,scope_version,laws,budget,omit_intermediate_observation):
    """Explicit caller admits no intermediate root observation diagnostic.

    Immutable exact actual HKB Map and nonempty current scope pin, observed-empty
    head slot and full FAST-probe budget regime, supplied
    single actual law, unfiltered set-valued head only. Refuses unsupported shapes;
    never silently fall back to another epistemic result class. Stale/invalid
    declared law checks, compete/guard/body closure, independent verifier and
    proof are the original strict PathRead. It does NOT promise observed +
    derived union or independent empirical HKB support.
    """
    if type(budget) is not int or not 0<=budget<=MAX_WORK:raise ValueError('explicit bounded audit budget required')
    if budget<MIN_BUDGET:return NonfunctionalAuditRead('deferred','full_fast_probe_omission_regime_required',None,budget,0,0,0,False,False)
    def refused(why):return NonfunctionalAuditRead('refused',why,None,budget,ADMISSION_WORK,ADMISSION_WORK,0,False,False)
    if type(binding) is not HKBReadBinding or not _binding_current(binding) or type(world) is not binding.map_type:return refused('actual_current_hkb_binding_required')
    if not all(type(x) is str and x.strip() and len(x)<=1024 for x in (owner,generation,context,scope_version)):return refused('explicit_current_owner_scope_pin_required')
    def current():return _binding_current(binding) and world.version==generation and world.scope_versions.get(context,'')==scope_version
    if not current():return refused('stale_current_scope')
    if type(omit_intermediate_observation) is not bool or not omit_intermediate_observation:return refused('explicit_no_intermediate_observation_required')
    if type(query) is not Query or not all(type(x) is str and x.strip() and len(x)<=1024 for x in (query.subject,query.predicate)) or query.object is not None or type(laws) is not tuple or len(laws)!=1 or type(laws[0]) is not binding.law_type:return refused('unfiltered_actual_declared_law_audit_required')
    role=world.schema.get(query.predicate)
    if role is None or role.functional is not False or world.entities.get(query.subject)!=role.domain:return refused('nonfunctional_typed_head_required')
    # Actual current closed-empty row inventory only. Requiring no head
    # edge rows also excludes legacy proof-name bound refusals (HKB IDs
    # can be longer than GOA's proof name bound). This is a paid lookup,
    # does not infer a negative fact and is independently replayed later.
    rows=world.lookup(context,query.subject,query.predicate)
    if type(rows) is not tuple or rows:return refused('current_empty_observation_slot_required')
    # Original independent proof path, exactly the existing non-probing
    # option. Full scope and declaration verification remains mandatory.
    try:
        z=read_path(world,owner=owner,context=context,query=query,laws=laws,budget=budget-WORK,direct_cap=0,audit_laws=True,independent_plan=True)
    except (ValueError,TypeError,KeyError,AttributeError):
        # Original implementation may reject a declaration/identifier after
        # beginning its bounded read; no partial receipt or optimistic charge.
        return NonfunctionalAuditRead('refused','invalid_strict_path_result',None,budget,budget,ADMISSION_WORK,FINAL_PIN_WORK,False,True)
    used=WORK+z.work_units
    if used>budget:raise AssertionError('nonfunctional audit hard cap')
    if not current():return NonfunctionalAuditRead('refused','final_current_pin_mismatch',None,budget,used,ADMISSION_WORK,FINAL_PIN_WORK,False,True)
    if z.direct_stage is not None:raise AssertionError('unexpected direct diagnostic')
    return NonfunctionalAuditRead(z.result.status if z.result is not None else 'unresolved',z.stop,z,budget,used,ADMISSION_WORK,FINAL_PIN_WORK,True,True)
