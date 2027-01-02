"""One strict detached acceptance contract for nested source diagnostics.

Supports exact proof-source exclusion, never HKB empirical support or native
source authority. Both current unfiltered catalog proof and independent
closed diagnostic tables must finish under a single pooled work cap.
"""
from dataclasses import dataclass
from .nested_source_independence import qualify_nested_sources
from .nested_source_completeness import verify_source_diagnostic_tables_current
from .law_catalog import MAX_WORK

@dataclass(frozen=True)
class QualifiedSourceDiagnostic:
    status:str
    reason:str
    diagnostic:object
    verification:object|None
    qualified_candidates:tuple
    qualified_unobserved_values:tuple
    work_units:int
    budget:int
    hkb_support_qualified:bool=False
    execution_permitted:bool=False
    write_permitted:bool=False


def read_qualified_sources(world,query,*,binding,catalog,pin,laws,total_work_units,
                           caller_exclusions=(),pairwise_distinct_leaves=False,
                           mode='shared_masks',**bounded_options):
    if type(total_work_units) is not int or not 0<=total_work_units<=MAX_WORK:
        raise ValueError('invalid pooled cap')
    r=qualify_nested_sources(world,query,binding=binding,catalog=catalog,pin=pin,laws=laws,
              total_work_units=total_work_units,caller_exclusions=caller_exclusions,
              pairwise_distinct_leaves=pairwise_distinct_leaves,mode=mode,**bounded_options)
    v=None;work=r.work_units
    if r.support_complete:
        v=verify_source_diagnostic_tables_current(world,query,r,binding=binding,catalog=catalog,pin=pin,laws=laws,
                  total_work_units=total_work_units-work,caller_exclusions=caller_exclusions,
                  pairwise_distinct_leaves=pairwise_distinct_leaves,mode='auto_tables',**bounded_options)
        work+=v.work_units
    if work>total_work_units:raise AssertionError('source diagnostic exceeded pooled cap')
    ok=bool(v is not None and v.ok and v.complete_negative_diagnostics)
    return QualifiedSourceDiagnostic('conditional_source_diagnostic' if ok else 'unqualified',
             v.reason if v is not None else r.reason,r,v,r.candidates if ok else (),
             r.unobserved_conditional_values if ok else (),work,total_work_units)
