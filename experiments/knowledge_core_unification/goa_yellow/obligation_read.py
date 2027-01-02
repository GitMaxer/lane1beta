"""Current strict path -> conditional evidence verification proposals.

This explicit operator cannot contact sources, write observations or re-fit a
law. It spends a bounded current-HKB read then independent obligation planning.
A plan is a testable need relative to declared Laws, not an observed fact.
"""
from dataclasses import dataclass
from .path_read import read_path
from .evidence_obligations import evidence_obligations
from .extraction import ExtractionBudget
from .proofs import Query, MAX_WORK

@dataclass(frozen=True)
class ObligationRead:
    owner:str
    generation:str
    context:str
    budget:int
    path:object
    proposal:object|None
    status:str
    reason:str
    execution_permitted:bool=False
    write_permitted:bool=False
    @property
    def work_units(self):return self.path.work_units+(self.proposal.work if self.proposal is not None else 0)


def read_obligations(world,*,owner:str,context:str,query:Query,laws:tuple,budget:int):
    if type(budget) is not int or budget<0:raise ValueError('nonnegative work cap required')
    if not isinstance(query,Query) or query.object is not None or not laws:
        raise ValueError('obligations require complete declared relation values')
    generation=world.version
    p=read_path(world,owner=owner,context=context,query=query,laws=laws,
                budget=min(budget//2,MAX_WORK),audit_laws=True,independent_plan=True)
    def finish(status,why,result=None):
        r=ObligationRead(owner,generation,context,budget,p,result,status,why)
        if r.work_units>budget:raise AssertionError('obligation work cap exceeded')
        return r
    if p.plan is None or p.verified_view is None or not p.verified_view.ok:
        return finish('unresolved','no_verified_current_path_view:'+p.stop)
    if world.version!=generation:return finish('refused','snapshot_changed')
    rem=min(budget-p.work_units,MAX_WORK)
    eb=ExtractionBudget(max_work_units=rem,max_candidates=0,max_seeds=1,max_roles=32,
                        max_role_checks=rem,max_lookups=rem,max_rows=rem,max_edges=256,max_nodes=128)
    result=evidence_obligations(world,p.plan.view,query,laws,owner=owner,
              verification_budget=eb,extension_budget=eb,budget=rem,support_cap=rem*2//3,
              complement=True,bitset=False)
    return finish(result.status,result.reason,result)


def schedule_current_obligations(world,read:ObligationRead,*,owner:str,
                                 observation_budget:int,work_budget:int,costs=None,utilities=None,
                                 method:str='greedy'):
    """Current-only conditional proposal ordering, never external contact/write.

    Observation budget uses caller cost units (or one per distinct proposed
    observation), not physical energy. Revalidation plans cannot be counted
    as immediate support. Re-read after any actual external Map revision.
    """
    from .evidence_schedule import schedule_evidence
    if (not isinstance(read,ObligationRead) or read.owner!=owner or
            read.generation!=world.version or read.proposal is None or
            read.write_permitted or read.execution_permitted):
        raise ValueError('stale or foreign obligation proposal')
    return schedule_evidence(read.proposal,observation_budget=observation_budget,
                             work_budget=work_budget,costs=costs,utilities=utilities,method=method)
