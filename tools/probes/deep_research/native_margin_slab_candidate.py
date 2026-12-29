"""Research candidate: select between raw ray and binding-slab direction.

Pure previews only; no owner or weights mutation. Comparison uses the actual
current training credit (not heldout) and identical scalar coefficient
inventory. The original CoupledMarginGuard must still perform the rounded
atomic write and final full-vocabulary checks.
"""
from __future__ import annotations
import math
import torch
from .native_margin_slab_geometry import direction_intervals,project_binding_conflicts

@torch.no_grad()
def preview_joint(guard,weights,read,scores,target,eos,coefs,d,radii,*,content_margin=.1,stop_margin=.1,rival_summary=None):
    """Compute effective raw readout for one exact guard-compatible proposal."""
    cols=sorted(coefs)
    if not cols or set(cols)!=set(radii) or not all(math.isfinite(float(coefs[c])) for c in cols):
        raise ValueError("invalid coefficient inventory")
    delta={c:float(coefs[c])*d.to(guard.x) for c in cols}
    old={c:weights[:,c].double() for c in cols}
    ds=torch.stack([guard.x@delta[c] for c in cols],dim=1)
    if rival_summary is not None and (rival_summary.guard is not guard or rival_summary.columns!=tuple(cols)):
        raise ValueError("foreign exact rival summary")
    margin_scale=guard._margin_scale(cols,ds) if rival_summary is None else rival_summary.margin_scale(ds)
    scale=min(margin_scale,
              min(guard._radius_scale(old[c],delta[c],float(radii[c])) for c in cols))
    proposed={c:(old[c]+scale*delta[c]).to(weights.dtype) for c in cols}
    replacement=torch.stack([guard.x@proposed[c].double() for c in cols],dim=1)
    if rival_summary is None:
        old_after=guard.scores.clone()
        old_after[:,cols]=replacement
        content_shortfall,role_shortfall=guard._shortfalls(old_after)
    else:
        content_shortfall,role_shortfall=rival_summary.rounded_shortfalls(replacement)
    valid=max(content_shortfall,role_shortfall)<=guard.tol and all(
        bool(torch.isfinite(proposed[c]).all()) and float(proposed[c].double().norm())<=float(radii[c])+1e-6*max(1.,float(radii[c]))
        for c in cols)
    x=read.double()
    after=scores.detach().double().clone()
    for c in cols:after[c]=x@proposed[c].double()
    others=after.clone();others[target]=-torch.inf
    if target==eos:
        role=float(after[eos]-others.max());content=None
        objective=(min(role,stop_margin),role)
    else:
        others[eos]=-torch.inf
        content=float(after[target]-others.max());role=float(after[target]-after[eos])
        # Do not let a large role margin hide bad content, or vice versa.
        # Minimize two separately capped margin shortfalls, then worst gap.
        objective=(min(content,content_margin)+min(role,stop_margin),min(content,role))
    return dict(scale=scale,content=content,role=role,objective=objective,valid=valid,content_shortfall=content_shortfall,role_shortfall=role_shortfall,
                rounded_delta_norm=math.sqrt(sum(float((proposed[c].double()-old[c]).square().sum()) for c in cols)))

@torch.no_grad()
def select_slab_candidate(guard,weights,read,scores,target,eos,coefs,raw,reference,radii,*,content_margin=.1,stop_margin=.1,budget_sq=None,preview_mode="full"):
    lo,hi=direction_intervals(guard.scores,guard.y,guard.eos,guard.content_floor,guard.role_floor,coefs,tolerance=guard.tol)
    budget=float(reference.double().square().sum()) if budget_sq is None else float(budget_sq)
    slab,geometry=project_binding_conflicts(guard.x,read,lo,hi,reference,budget_sq=budget)
    if float(raw.double().square().sum())>budget+1e-8:
        raise ValueError("raw direction outside matched norm budget")
    if preview_mode not in ("full","exact_summary"):
        raise ValueError("invalid candidate preview mode")
    if preview_mode=="exact_summary":
        from .native_exact_rival_summary import ExactRivalSummary
        rival_summary=ExactRivalSummary(guard,coefs)
    else:rival_summary=None
    options={"raw":raw,"slab":slab,"reference":reference}
    previews={k:preview_joint(guard,weights,read,scores,target,eos,coefs,d,radii,
          content_margin=content_margin,stop_margin=stop_margin,rival_summary=rival_summary) for k,d in options.items()}
    # Fixed ordering on exact ties. Choices from actual current teacher
    # read+target and stored old physical rows only, not reserve evaluation.
    valid=[k for k in options if previews[k]["valid"]]
    if not valid:
        # A zero direction has no actual weight displacement; it does not
        # create a fake scored event or negotiate an invalid rounded floor.
        options["no_write"]=torch.zeros_like(reference)
        previews["no_write"]=preview_joint(guard,weights,read,scores,target,eos,coefs,options["no_write"],radii,
             content_margin=content_margin,stop_margin=stop_margin,rival_summary=rival_summary)
        if not previews["no_write"]["valid"]:raise RuntimeError("no valid rounded candidate including no-write")
        valid=["no_write"]
    chosen=max(valid,key=lambda k:previews[k]["objective"])
    return options[chosen],dict(chosen=chosen,preview=previews,geometry=geometry,
        source_rows=len(lo),coefficient_columns=sorted(coefs))
