"""Analytical advisory on an internally verified current interval receipt.

This does not authenticate external IntervalState/booleans or create proof.
It only reads the exact current session-owned published receipt, charges
bounded decision work, and considers the caller's explicit tolerance/value.
Caller must debit the returned fee from the same cumulative resource pool.
"""
from dataclasses import dataclass
try:
    from .incremental_interval_delta import DeltaIntervalSearch
    from .incremental_interval import reserve_shape
except ImportError:
    from incremental_interval_delta import DeltaIntervalSearch
    from incremental_interval import reserve_shape

@dataclass(frozen=True)
class IntervalUtility:
    max_gap:int
    precision_bonus:float=.25
    work_penalty:float=.1
    def __post_init__(self):
        if type(self.max_gap) is not int or self.max_gap<0 or not 0<=self.precision_bonus<=1 or not 0<=self.work_penalty<=1:
            raise ValueError('explicit bounded interval utility')

@dataclass(frozen=True)
class BudgetFrontier:
    status:str
    action:str
    fee:int
    final_reserve:int
    free_for_middle:int
    middle_budget:int
    maximum_gain:float
    unavoidable_cost_lower:int
    execution_permitted:bool=False

def _frontier_from_verified_step(session,world,token,step,utility,query_cap,remaining,requested_middle):
    """Trusted internal seam: exact session-owned receipt; not a new proof.

    The reserve is sufficient for re-auditing the unchanged current state
    with existing full solver. Any middle delta growth separately protects
    prospective final audit via its own built-in cumulative escrow.
    """
    if not isinstance(session,DeltaIntervalSearch) or not isinstance(utility,IntervalUtility):
        raise ValueError('internal verified session + caller utility required')
    if type(query_cap) is not int or query_cap<=0 or type(remaining) is not int or not 0<=remaining<=query_cap or type(requested_middle) is not int or requested_middle<0:
        raise ValueError('explicit remaining budget')
    # Fixed scalar/bit-word feature/identity cost, no graph row scan.
    w=max(1,(session._graph.size+63)//64);fee=10+8*w
    if remaining<fee:return BudgetFrontier('advisory_budget','direct_final',0,0,0,0,0.,0)
    if (not session._identity(world,session._fg,token) or step is None or not step.ok
        or step.state is not session._last or step.audit is not session._audit
        or step.total_work!=session._used or step.final_verified!=session._published_final
        or remaining>session._cap-session._used):
        return BudgetFrontier('unbound_receipt','direct_final',fee,0,0,0,0.,0)
    s=step.state;n=session._graph.size
    colored=n-s.singletons.bit_count()-s.uncovered.bit_count()-s.current.bit_count()
    sh=[s.greedy.bit_count(),0 if s.best==s.greedy else s.best.bit_count(),len(s.classes),colored,
        s.current.bit_count(),len(s.splits),len(s.leaves),len(s.queue)]
    # Actual old full audit's conservative shape reserve plus initial identity,
    # shape arithmetic and thaw. Unchanged state reapplies independent audit;
    # not a guarantee of any additional solver progress.
    final=reserve_shape(w,*sh)+4+sh[2]+sh[5]+sh[6]+sh[7]+4+3+5*w
    free=max(0,remaining-fee-final)
    gap=s.upper-s.lower;accepted=gap<=utility.max_gap
    maxgain=(0. if accepted else 1.)+utility.precision_bonus*gap/max(1,n)
    # Independent full audit header alone is a lower bound on any new full
    # audit; deliberately weak, cannot overstate unavoidable cost.
    lower=20+8*w
    if step.final_verified and (gap==0 or (accepted and maxgain<=utility.work_penalty*lower/query_cap)):
        return BudgetFrontier('analytical_stop','stop',fee,final,free,0,maxgain,lower)
    if step.final_verified and accepted and remaining-fee<final:
        return BudgetFrontier('retain_audited_interval','stop',fee,final,free,0,maxgain,lower)
    if free<max(16,n*4):
        return BudgetFrontier('no_safe_middle','direct_final',fee,final,free,0,maxgain,lower)
    # Clamp caller's chosen allocation, never invent a stage policy.
    # No prediction of optimum/visits and never borrow final reserve.
    middle=min(free,requested_middle)
    if middle<=0:return BudgetFrontier('no_requested_middle','direct_final',fee,final,free,0,maxgain,lower)
    return BudgetFrontier('bounded_middle','middle',fee,final,free,middle,maxgain,lower)
