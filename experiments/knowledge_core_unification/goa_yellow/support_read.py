"""Opt-in GOA source-independence evidence read after strict path closure.

This produces conditional support and explicit current witness references,
not an independently valid scientific law, new HKB observation, or native
execution right. Uses actual HKB typed Law source groups and full head values.
"""
from dataclasses import dataclass
from .path_read import read_path
from .source_support import support_hkb
from .extraction import ExtractionBudget
from .proofs import Query, MAX_WORK

@dataclass(frozen=True)
class SupportRead:
    owner:str
    generation:str
    context:str
    budget:int
    path:object
    support:object|None
    status:str
    reason:str
    execution_permitted:bool=False
    @property
    def work_units(self):return self.path.work_units+(self.support.work if self.support is not None else 0)


def read_support(world,*,owner:str,context:str,query:Query,laws:tuple,budget:int,
                 method:str='complement_scalar') -> SupportRead:
    if type(budget) is not int or budget<0:raise ValueError('nonnegative work cap required')
    if not isinstance(query,Query) or query.object is not None or not laws:
        raise ValueError('source support must inspect all declared head values')
    if method not in ('complement_scalar','masked','masked_blockers'):
        raise ValueError('unsupported source support algorithm')
    generation=world.version
    # Reserve the second half for independent source support reconstruction;
    # unused path budget is available to the bounded support operator.
    p=read_path(world,owner=owner,context=context,query=query,laws=laws,
                budget=min(budget//2,MAX_WORK),audit_laws=True,independent_plan=True)
    def finish(status,why,s=None):
        r=SupportRead(owner,generation,context,budget,p,s,status,why)
        if r.work_units>budget:raise AssertionError('support work cap exceeded')
        return r
    if (p.result is None or p.result.status!='derived' or not p.result.complete or
            not p.independent_plan or p.plan is None):
        status=p.result.status if p.result is not None else 'unresolved'
        return finish(status,'path_not_independently_closed:'+p.stop)
    if world.version!=generation:return finish('refused','snapshot_changed')
    rem=min(budget-p.work_units,MAX_WORK)
    eb=ExtractionBudget(max_work_units=rem,max_candidates=0,max_seeds=1,max_roles=32,
                        max_role_checks=rem,max_lookups=rem,max_rows=rem,max_edges=256,max_nodes=128)
    s=support_hkb(world,p.plan.view,query,laws,owner=owner,verification_budget=eb,
                  extension_budget=eb,budget=rem,bitset=method!='complement_scalar',
                  backpointers=method!='complement_scalar',blockers=method=='masked_blockers',
                  complement=True,shared_prefix=True)
    return finish(s.status,s.reason,s)
