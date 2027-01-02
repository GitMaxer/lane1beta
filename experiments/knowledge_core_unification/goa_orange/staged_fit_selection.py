"""Stop at a sufficient FIT mean; independent CAL remains one-shot.

This experimental policy accepts an absolute accuracy/loss sufficiency
criterion before paying for nested affine/rank CV. The criterion is not a
guarantee and no CAL/HELD rows enter either stage. No runtime permission.
"""
from dataclasses import dataclass,field
from time import perf_counter
from .risk_compute_selection import fit_outer,risk_table,decide,FitDecision,NestedFit

@dataclass(frozen=True)
class StagedFit:
    nested:NestedFit
    decision:FitDecision
    mean_only:bool
    mean_probe_ms:float
    fit_ms:float
    mean_folds:int
    expensive_folds:int
    execution_permitted:bool=field(default=False,init=False)

def fit_staged(X,Y,groups,*,task,compact_rank,tolerance,scale_reference=None,
               mean_fail_limit=.05,mean_loss_limit=.25):
    """Fixed mean sufficiency; no retry after later independent CAL."""
    if not 0<=mean_fail_limit<=.20 or not 0<=mean_loss_limit<=4.:
        raise ValueError("fixed bounded FIT sufficiency")
    t0=perf_counter()
    kw=dict(task=task,compact_rank=compact_rank,scale_reference=scale_reference)
    probe=fit_outer(X,Y,groups,models_requested=("mean",),**kw)
    n=probe.outer_training_fits+1
    risk=risk_table(probe,tolerance)["mean"]
    if risk.fail_rate<=mean_fail_limit and risk.loss<=mean_loss_limit:
        choice=FitDecision("candidate_only","mean","staged_cost_full",("mean",),
                           risk,probe.final.full_budget,.20)
        return StagedFit(probe,choice,True,probe.fit_ms,1000*(perf_counter()-t0),n,0)
    # Reuse the exact mean outer and final artifacts. Only expensive classes
    # are fit after the failed sufficiency check, never inspect CAL.
    exp=fit_outer(X,Y,groups,models_requested=("rank_small","rank_best","full"),**kw)
    from dataclasses import replace
    final=replace(exp.final,models={**probe.final.models,**exp.final.models},
                  fit_ms=probe.final.fit_ms+exp.final.fit_ms)
    nested=replace(exp,final=final,outer_errors={**probe.outer_errors,**exp.outer_errors},
                   fit_ms=probe.fit_ms+exp.fit_ms)
    choice=replace(decide(nested,tolerance,"cost_full"),policy="staged_cost_full")
    return StagedFit(nested,choice,False,probe.fit_ms,1000*(perf_counter()-t0),n,n)
