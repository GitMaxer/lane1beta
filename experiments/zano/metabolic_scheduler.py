"""Wave 37: causal, budgeted exact-witness compute scheduler.

Chemical features and residual predict *when to look*, never whether
the native state is fixed. Missing a check can lose acceleration only.
No physical or training-state approximation, ATP debit or power model.
"""
from dataclasses import dataclass
import math
from dual_time import Epoch


@dataclass(frozen=True)
class ComputePolicy:
    mode: str = "metabolic"
    max_checks: int = 16
    max_gap: int = 24
    min_remaining: int = 4
    periodic_gap: int = 8
    # Declared work-score ratio, not measured energy. One omitted native
    # projection scores one unit; check and setup are hypothetical costs.
    check_cost: float = .05
    setup_cost: float = 1.
    min_net_gain: float = 2.

    def __post_init__(self):
        if (self.mode not in ("metabolic","metabolic_reserved","periodic")
                or any(type(v) is not int for v in (self.max_checks,self.max_gap,
                                                     self.min_remaining,self.periodic_gap))
                or not 1<=self.max_checks<=512 or not 1<=self.max_gap<=512
                or not 2<=self.min_remaining<=512
                or not 1<=self.periodic_gap<=self.max_gap
                or any(type(v) not in (int,float) or not math.isfinite(v) or v<0
                       for v in (self.check_cost,self.setup_cost,self.min_net_gain))):
            raise ValueError("compute policy")

    def affordable(self,remaining):
        return (remaining>=self.min_remaining
                and remaining-self.check_cost-self.setup_cost>=self.min_net_gain)


@dataclass(frozen=True)
class Observation:
    retention: float
    local_gain: float
    zonal_coverage: float
    residual: float

    def __post_init__(self):
        values=(self.retention,self.local_gain,self.zonal_coverage,self.residual)
        if (any(type(v) not in (int,float) or not math.isfinite(v) for v in values)
                or not .35<=self.retention<=.92 or not 0<=self.local_gain<=1
                or not 0<=self.zonal_coverage<=1 or not 0<=self.residual<=2):
            raise ValueError("native observation")


def next_gap(policy,obs):
    """Heuristic scheduling only: no convergence or future error assertion.

    Retention is the *actual* native ACh-dependent scalar. Local gain is
    the native ATP/(1+(Ado/.35)^2) average, coverage is actual winner-zone
    support. Estimate decay time from mean residual with an FP32-scale
    target, capped more tightly when strongly driven. Zonal clamping can
    reach a fixed point much faster than the estimate, so cap the gap.
    High retention / weak coverage increase the maximum probe spacing.
    """
    if type(policy) is not ComputePolicy:
        raise ValueError("policy")
    if policy.mode=="periodic":
        return policy.periodic_gap
    if type(obs) is not Observation:
        raise ValueError("observation")
    floor=2.**-22
    decay_ticks=0 if obs.residual<=floor else math.log(floor/obs.residual)/math.log(obs.retention)
    # Strong qualified zonal drive can override recurrence early.
    drive=obs.zonal_coverage*obs.local_gain
    # 3..24 by design; stronger chemical release permits tighter sampling.
    drive_cap=max(3,math.ceil(policy.max_gap*(1-.85*drive)))
    # Higher residual implies checking each step is wasteful; near the
    # numerical floor, probe frequently, but still require native bits.
    predicted=max(2,math.ceil(.22*decay_ticks))
    return min(policy.max_gap,drive_cap,predicted)


class ProbeScheduler:
    """One epoch. Only chronological ticks, hard check budget.

    Caller runs native integrate at every tick until an independent bitwise
    witness. No external receipt can authorize a skipped projection.
    """
    def __init__(self,policy,epoch):
        if type(policy) is not ComputePolicy or type(epoch) is not Epoch:
            raise ValueError("scheduler contract")
        self.policy=policy; self.epoch=epoch
        self.due=epoch.start; self.count=0; self.last=epoch.start-1
        self.pending=None; self.admitted=False
        self.probes=[]; self.gaps=[]; self.refusals={}

    def _refuse(self,reason):
        self.refusals[reason]=self.refusals.get(reason,0)+1
        return False

    def should_probe(self,tick):
        if (type(tick) is not int or tick!=self.last+1 or tick>=self.epoch.end
                or self.pending is not None or self.admitted):
            raise ValueError("probe clock")
        self.last=tick
        if not self.policy.affordable(self.epoch.end-tick-1):
            return self._refuse("insufficient_horizon_or_cost")
        if self.count>=self.policy.max_checks:
            return self._refuse("budget_exhausted")
        if tick<self.due:
            return self._refuse("cadence")
        self.pending=tick
        return True

    def record(self,tick,fixed,obs=None):
        if (type(tick) is not int or tick!=self.pending or type(fixed) is not bool
                or (not fixed and self.policy.mode!="periodic" and type(obs) is not Observation)):
            raise ValueError("unmatched native probe")
        self.pending=None; self.count+=1
        self.probes.append(tick)
        if fixed:
            self.admitted=True
            return
        gap=next_gap(self.policy,obs)
        if self.policy.mode=="metabolic_reserved":
            # Preserve budget across the remaining affordable horizon.
            # Do not consume all checks early merely because the residual
            # is small. A strict max_gap can make full coverage infeasible
            # on a very long epoch; in that case budget still wins.
            left=self.policy.max_checks-self.count
            last=self.epoch.end-1-self.policy.min_remaining
            # Work-score guard may make the effective last tick earlier.
            while last>tick and not self.policy.affordable(self.epoch.end-last-1):
                last-=1
            if left>0:
                reserve=math.ceil(max(0,last-tick)/left)
                gap=min(self.policy.max_gap,max(gap,reserve))
        self.gaps.append(gap)
        self.due=tick+gap
