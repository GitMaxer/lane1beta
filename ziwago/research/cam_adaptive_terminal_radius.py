"""Experimental TRAIN-only reserve-aware radius qualification.

No physical owner, no held labels, no W write. Reference is a fully verified
polished candidate at cap2. Smaller radius must certify a predeclared fraction
of its measured TRAIN minimum slack. Unknown never moves proof lower endpoint.
"""
from dataclasses import dataclass,replace
import math
import torch
from .cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin

@dataclass(frozen=True)
class AdaptiveRadiusPolicy:
    reference:SparseTerminalPolicy=SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4)
    retained_slack_fraction:float=.75
    absolute_slack_reserve:float=.005
    starting_radius:float=1.75
    attempts:int=6

    def __post_init__(self):
        if (type(self.reference) is not SparseTerminalPolicy or self.reference.radius!=2. or self.reference.polish_rounds<1
                or any(type(x) not in (int,float) or not math.isfinite(x) for x in (self.retained_slack_fraction,self.absolute_slack_reserve,self.starting_radius))
                or not .5<=self.retained_slack_fraction<=1 or not 0<=self.absolute_slack_reserve<=.05
                or not 0<self.starting_radius<2 or type(self.attempts) is not int or not 2<=self.attempts<=8):
            raise ValueError("Bounded exact adaptive radius qualification")

def verified_slack(receipt):
    if receipt["status"]!="certified_feasible":return None
    scan=receipt["scan"]
    return min(scan["rounded_primal_lower"],scan["native_fp32_primal_lower"])

def _classify(receipt,target):
    actual=verified_slack(receipt)
    if actual is not None and actual>=target:return "target_feasible"
    if receipt["status"]=="already_satisfied":
        # No correction is needed for base feasibility; the reference
        # bypasses adaptation in this case. Do not invent a target proof.
        return "unresolved"
    upper=receipt.get("best_dual_upper",receipt.get("dual",{}).get("dual_upper"))
    if upper is not None and math.isfinite(upper) and upper<target-1e-5:return "target_infeasible"
    return "unresolved"

def _bounds(rows):
    lo=max([0.]+[r["radius"] for r in rows if r["classification"]=="target_infeasible"])
    hi=min([r["radius"] for r in rows if r["classification"]=="target_feasible"],default=None)
    if hi is not None and lo>=hi:raise RuntimeError("Contradictory numerical radius-target bracket")
    return lo,hi

def _next(rows):
    lo,hi=_bounds(rows)
    if hi is None:return None
    points=sorted({lo,hi}|{r["radius"] for r in rows if lo<r["radius"]<hi})
    a,b=max(zip(points,points[1:]),key=lambda p:(p[1]-p[0],-p[0]))
    return (a+b)/2 if b-a>1e-4 else None

def qualify_adaptive_radius(W,X,Y,T,eos,policy=AdaptiveRadiusPolicy()):
    """Return candidate and receipts; never install a detached candidate.

    Fixed TRAIN bank, reference R2 polished, target fraction and reserve
    determined only from full reference witness. Maximize the slack at each
    radius by bounded polishing. Radius proof uses lower and upper evidence,
    not merely a failed optimizer or a guessed feasibility cutoff.
    """
    from ziwago.organism.trainer_handoff import data_sha256
    if type(policy) is not AdaptiveRadiusPolicy:raise ValueError("Exact adaptive radius policy")
    base=data_sha256([W,X,Y,T])
    candidate,reference=solve_sparse_terminal_margin(W,X,Y,T,eos,policy.reference)
    common=dict(status="reference_not_feasible",bank_sha256=data_sha256([X,Y,T]),input_projector_sha256=data_sha256(W),
                reference=reference,target_slack=None,retained_slack_fraction=policy.retained_slack_fraction,
                absolute_slack_reserve=policy.absolute_slack_reserve,starting_radius=policy.starting_radius,
                attempt_budget=policy.attempts,actual_projector_writes=0,physical_ticks=0,release_permitted=False)
    if candidate is None:
        if data_sha256([W,X,Y,T])!=base:raise RuntimeError("Detached reference modified inputs")
        return None,dict(common,status="already_satisfied" if reference["status"]=="already_satisfied" else "reference_not_feasible",
                         certified_lower=None,certified_upper=None,selected_radius=None,selected_index=None,trials=[])
    slack=verified_slack(reference)
    target=min(slack,max(policy.absolute_slack_reserve,policy.retained_slack_fraction*slack))
    def row(radius,C,r):
        changed=[];patch=[];sha=None
        if C is not None:
            changed=torch.where((C!=W).any(0))[0].tolist()
            patch=C[:,changed].tolist();sha=data_sha256(C)
        return dict(radius=radius,classification=_classify(r,target),receipt=r,candidate_sha256=sha,changed_columns=changed,candidate_patch=patch)
    rows=[row(2.,candidate,reference)];best=candidate;selected=0
    assert rows[0]["classification"]=="target_feasible"
    for j in range(1,policy.attempts):
        radius=policy.starting_radius if j==1 else _next(rows)
        if radius is None:break
        C,r=solve_sparse_terminal_margin(W,X,Y,T,eos,replace(policy.reference,radius=radius))
        rows.append(row(radius,C,r))
        if rows[-1]["classification"]=="target_feasible" and radius<rows[selected]["radius"]:
            best=C;selected=j
    lo,hi=_bounds(rows)
    if hi!=rows[selected]["radius"] or data_sha256([W,X,Y,T])!=base:raise RuntimeError("Detached adaptive radius changed bank or selection")
    return best,dict(common,status="certified_target_feasible",target_slack=target,certified_lower=lo,certified_upper=hi,
             selected_radius=hi,selected_index=selected,trials=rows)
