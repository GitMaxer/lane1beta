"""Explicit observed-slot API with current independent local or raw audit."""
from dataclasses import dataclass,replace
from .fact_dispatch import FactBudget, read_fact_only,verify_fact_only,verify_fact_only_raw
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class QualifiedFactRead:
    status:str
    reason:str
    diagnostic:object
    verification:object|None
    observations:tuple
    competing_law_keys:tuple
    work_units:int
    budget:int
    laws_evaluated:bool=False
    logical_conclusion_qualified:bool=False
    execution_permitted:bool=False


def read_qualified_fact(world,query,*,catalog,pin,total_work_units,binding=None,
                        laws=None,raw_audit=False,budget=FactBudget(max_work_units=100000)):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK or type(raw_audit) is not bool:
        raise ValueError('invalid pooled fact cap')
    if raw_audit and (binding is None or type(laws) is not tuple):
        raise ValueError('raw audit requires complete caller declarations')
    r=read_fact_only(catalog,world,pin,query,replace(budget,max_work_units=min(total_work_units,budget.max_work_units)))
    v=None;work=r.work_units
    if r.complete_observation_slot:
        vb=replace(budget,max_work_units=min(budget.max_work_units,total_work_units-work))
        if raw_audit:v=verify_fact_only_raw(binding,world,laws,pin,query,r,vb)
        else:v=verify_fact_only(catalog,world,pin,query,r,vb)
        work+=v.work_units
    if work>total_work_units:raise AssertionError('observation-only cap exceeded')
    ok=bool(v is not None and v.ok)
    return QualifiedFactRead('observed_slot_'+r.status if ok else 'unqualified',
          v.reason if v is not None else r.reason,r,v,r.observations if ok else (),
          r.competing_law_keys if ok else (),work,total_work_units)
