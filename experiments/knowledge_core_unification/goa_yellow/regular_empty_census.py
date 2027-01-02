"""Cheaper exact current right-regular empty-slot census.

Default of the explicit why-not intent. All observations and closure are
independently current verified. No cause, sufficiency, possible-world or
negative fact claim. No object or future source proposed.
"""
from dataclasses import dataclass,replace
from .regular_why_not import (_Meter,_typed_target,_status,_need_questions,
    WhyNotBudget,WhyNotVerification)
from .regular_recursive import regular_recursive,verify_regular,RegularResult
from .recursive_reasoning import RecursiveBudget,_Stop,_Refuse
from .law_catalog import CatalogBudget
from .proofs import Query,MAX_WORK

@dataclass(frozen=True)
class EmptySlotQuestion:
    subject:str
    predicate:str
    domain:str
    target_type:str
    owner:str
    generation:str
    context:str
    scope_version:str
    object:None=None
    epistemic_status:str='unknown_current_demanded_slot_empty'
    execution_permitted:bool=False
    write_permitted:bool=False

@dataclass(frozen=True)
class EmptyCensusResult:
    status:str
    reason:str
    pin:object
    query:Query
    target:str|None
    closure:RegularResult|None
    questions:tuple[EmptySlotQuestion,...]
    work:int
    closure_work:int
    current_verification_work:int
    census_work:int
    complete:bool
    episteme:str='current_closure_only_not_semantic_impossibility'
    execution_permitted:bool=False
    write_permitted:bool=False
    hkb_support_qualified:bool=False

def _census(world,r,signatures,target,why_budget,m):
    m.charge(1+len(r.values));status=_status(r,target)
    if not _need_questions(status):return status,()
    q=[];pin=r.pin
    for s in signatures:
        m.charge()
        if s.rows:continue
        if len(q)>=why_budget.max_questions:raise _Stop('empty_census_question_limit')
        m.charge(2);role=world.schema[s.predicate]
        if world.entities.get(s.subject)!=role.domain:raise _Refuse('ill_typed_current_empty_slot')
        q.append(EmptySlotQuestion(s.subject,s.predicate,role.domain,role.target,pin.owner,pin.generation,pin.context,pin.scope_version))
    return status,tuple(q)

def read_right_empty_census(binding,world,pin,query,laws,*,total_work_units,target=None,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),why_budget=WhyNotBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded empty census total work required')
    pre=_Meter(total_work_units);rw=vw=cw=0
    def out(status,reason,closure=None,q=(),complete=False):
        result=EmptyCensusResult(status,reason,pin,query,target,closure,q,pre.work+rw+vw+cw,rw,vw,pre.work+cw,complete)
        assert result.work<=total_work_units
        return result
    try:_typed_target(binding,world,query,target,pre)
    except _Stop:return out('deferred','target_check_limit')
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return out('refused',str(ex))
    r=regular_recursive(binding,world,pin,query,laws,budget=replace(budget,max_work_units=min(total_work_units-pre.work,budget.max_work_units)),catalog_budget=catalog_budget)
    rw=r.work
    if not r.complete:return out(r.status,r.reason)
    v=verify_regular(binding,world,laws,r,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-pre.work-rw,budget.max_work_units)),catalog_budget=catalog_budget,capture_slots=True)
    vw=v.work
    if not v.ok or v.slot_signatures is None:return out('deferred',v.reason)
    m=_Meter(total_work_units-pre.work-rw-vw)
    try:
        status,q=_census(world,r,v.slot_signatures,target,why_budget,m);cw=m.work
        return out(status,'exact_current_demanded_empty_slots_no_cause_attribution',r,q,True)
    except _Stop as ex:cw=m.work;return out('deferred',str(ex))
    except (_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:cw=m.work;return out('refused',str(ex))

def verify_right_empty_census(binding,world,pin,query,laws,result,*,total_work_units,target=None,budget=RecursiveBudget(),catalog_budget=CatalogBudget(),why_budget=WhyNotBudget()):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:raise ValueError('bounded independent empty census verification')
    m=_Meter(total_work_units);vw=0;iv=None
    try:
        m.charge()
        if type(result) is not EmptyCensusResult or result.complete is not True or result.pin!=pin or result.query!=query or result.target!=target or result.execution_permitted is not False or result.write_permitted is not False or result.hkb_support_qualified is not False or result.episteme!='current_closure_only_not_semantic_impossibility':raise _Refuse('invalid_empty_census_result')
        _typed_target(binding,world,query,target,m)
        v=verify_regular(binding,world,laws,result.closure,pin=pin,query=query,budget=replace(budget,max_work_units=min(total_work_units-m.work,budget.max_work_units)),catalog_budget=catalog_budget,capture_slots=True);vw=v.work
        if not v.ok or v.slot_signatures is None:return WhyNotVerification(False,v.reason,m.work+vw)
        iv=_Meter(total_work_units-m.work-vw)
        status,expected=_census(world,result.closure,v.slot_signatures,target,why_budget,iv)
        if type(result.questions) is not tuple or len(result.questions)>why_budget.max_questions:raise _Refuse('invalid_empty_census_shape')
        iv.charge(len(result.questions)+len(expected))
        if not all(type(q) is EmptySlotQuestion and q.object is None and q.execution_permitted is False and q.write_permitted is False and all(type(x) is str for x in (q.subject,q.predicate,q.domain,q.target_type,q.owner,q.generation,q.context,q.scope_version,q.epistemic_status)) for q in result.questions):raise _Refuse('invalid_empty_census_question')
        if result.status!=status or result.questions!=expected:raise _Refuse('incomplete_or_foreign_empty_census')
        return WhyNotVerification(True,'independent_current_closure_and_exact_empty_census',m.work+vw+iv.work)
    except (_Stop,_Refuse,ValueError,TypeError,KeyError,AttributeError) as ex:return WhyNotVerification(False,str(ex),m.work+vw+(iv.work if iv else 0))
