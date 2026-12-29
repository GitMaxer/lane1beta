"""Research-only bounded paired event credit; no inference or replay writes.

All features are prior actual supervised native rows from one disposable
yoked wave. A natural winning terminal is guarded from its first observed
post-learning margin, not from an invented future frame. At an actual EOS
learning event, the optional rank-two projection protects the immediately
preceding observed content-vs-EOS gap before any historical scaling.
"""
from __future__ import annotations
import math
import torch

MODES=("projector_terminal_guard","projector_paired_guard")
_TOL=2e-6


def terminal_floor(margin:float)->float|None:
    """Positive local historical floor; full post-wave certificate is separate."""
    if not math.isfinite(margin):raise ValueError("Nonfinite terminal margin")
    if margin<=1e-5:return None
    return max(.15,.5*margin) if margin>=.15 else .5*margin


def _gaps(W,x,target):
    z=x@W
    return z[target]-z[torch.arange(z.numel())!=target]


def _projection(x,e,first,first_col,eos):
    D=torch.outer(x,e)
    if first is None:return D,0.,None
    # In Frobenius coordinates A = first*(one_hot(content)-one_hot(EOS))^T.
    # Projection on <A,D> >= 0 has norm no larger than the native proposal.
    A=torch.zeros_like(D,dtype=torch.float64)
    A[:,first_col]=first.double();A[:,eos]=-first.double()
    numerator=float((A*D.double()).sum());denominator=float(A.square().sum())
    if denominator<=1e-12:raise ValueError("Zero paired observed feature")
    coefficient=max(0.,-numerator/denominator)
    return (D.double()+coefficient*A).float() if coefficient else D,coefficient,numerator


def guarded_step(W,x,e,gain,*,eos,target,history,first=None,first_col=None):
    """Pure bounded CPU FP32 proposal. Histories are (feature, floor) tuples."""
    if (W.ndim!=2 or W.dtype!=torch.float32 or W.device.type!="cpu" or W.numel()>1_000_000
            or x.shape!=(W.shape[0],) or e.shape!=(W.shape[1],) or x.dtype!=W.dtype or e.dtype!=W.dtype
            or x.device!=W.device or e.device!=W.device
            or type(eos) is not int or type(target) is not int or not 0<=eos<W.shape[1] or not 0<=target<W.shape[1]
            or not math.isfinite(gain) or not 0<gain<=2.5 or len(history)>128
            or not all(torch.isfinite(q).all() for q in (W,x,e))
            or ((first is None)!=(first_col is None))
            or first is not None and (target!=eos or first_col==eos or type(first_col) is not int or not 0<=first_col<W.shape[1]
                or first.shape!=x.shape or first.dtype!=x.dtype or first.device!=x.device or not torch.isfinite(first).all())):
        raise ValueError("Require bounded exact paired native SGD inputs")
    D,coefficient,conflict=_projection(x,e,first,first_col,eos)
    native_norm=float(torch.outer(x,e).double().norm())*gain
    projected_norm=float(D.double().norm())*gain
    if not torch.isfinite(D).all() or not math.isfinite(native_norm) or not math.isfinite(projected_norm):
        raise ValueError("Nonfinite native projector proposal")
    if projected_norm>native_norm+_TOL:raise RuntimeError("Projected proposal exceeds native norm")
    if any(v.shape!=x.shape or v.dtype!=W.dtype or v.device!=W.device or not torch.isfinite(v).all() or not math.isfinite(f) or f<=0 for v,f in history):
        raise ValueError("Invalid witnessed terminal history")
    # On-line analytical bound, using FP64 affine slopes; final rounded
    # full-vocabulary checks are authoritative. No extra physical event.
    scale=1.
    if history:
        X=torch.stack([v for v,_ in history]);F=torch.tensor([v for _,v in history],dtype=torch.float64)
        G=X.double()@W.double();B=(X.double()@D.double())*gain
        mask=torch.arange(W.shape[1])!=eos
        current=G[:,eos,None]-G[:,mask]
        slope=B[:,eos,None]-B[:,mask]
        if bool((current<F[:,None]-_TOL).any()):raise RuntimeError("Historical terminal floor lost before update")
        negative=slope<0
        if bool(negative.any()):
            slack=(current-F[:,None]).clamp_min(0.)
            scale=min(1.,float((slack[negative]/(-slope[negative])).min()))
    nominal=scale
    before_pair=None if first is None else float((first@W)[first_col]-(first@W)[eos])
    before_terminal=float(_gaps(W,x,eos).min()) if target==eos else None
    # Include actual current terminal (not historical yet) and pair gap.
    # A rejected rounded candidate may backtrack to zero. Zero is recorded
    # as a blocked projector write, never a fake physiological update.
    for attempt in range(14):
        C=W.clone();C.add_(D,alpha=gain*scale)
        after_pair=None if first is None else float((first@C)[first_col]-(first@C)[eos])
        after_terminal=float(_gaps(C,x,eos).min()) if target==eos else None
        minimum_slack=min((float(_gaps(C,v,eos).min())-floor for v,floor in history),default=None)
        applied=float((C.double()-W.double()).norm())
        if (torch.isfinite(C).all() and math.isfinite(applied) and (minimum_slack is None or minimum_slack>=-_TOL)
                and (before_pair is None or after_pair>=before_pair-_TOL)
                and (before_terminal is None or after_terminal>=before_terminal-_TOL)
                and applied<=native_norm+_TOL):
            break
        scale=scale*.5 if attempt<12 else 0.
    else:raise RuntimeError("Rounded paired candidate violates constraints")
    return C,dict(projection_coefficient=coefficient,native_pair_direction=conflict,
        nominal_scale=nominal,scale=scale,backtracks=attempt,native_update_norm=native_norm,projected_proposal_norm=projected_norm,requested_update_norm=projected_norm*scale,
        applied_delta_norm=applied,guard_count=len(history),min_floor_slack=minimum_slack,
        first_gap_before=before_pair,first_gap_after=after_pair,
        current_eos_before=before_terminal,current_eos_after=after_terminal,
        write_nonzero=bool(torch.count_nonzero(C-W)))


def scoped_step(s,loop,row,x,e,gain):
    from ziwago.organism.trainer_handoff import data_sha256
    W=loop.w_projector;eos=loop.token_to_col[s["core"].eos_token_id]
    target=loop.token_to_col[row["target_token_id"]];first=None;first_col=None;pair_index=None
    # Exact position-one terminal, immediately preceding same admitted pair.
    if row["target_is_eos"] and s["mode"]=="projector_paired_guard":
        prev=s["rows"][row["index"]-1]
        if prev["position"]!=0 or prev["target_is_eos"]:raise RuntimeError("Unexpected pair predecessor")
        if prev["updated"]:
            previous=prev["projector_credit"]
            first=torch.tensor(previous["feature"],dtype=W.dtype,device=W.device)
            first_col=loop.token_to_col[prev["target_token_id"]];pair_index=prev["index"]
    history=s.setdefault("terminal_history",[])
    C,receipt=guarded_step(W,x,e,gain,eos=eos,target=target,
        history=[(v,f) for _,v,f in history],first=first,first_col=first_col)
    before=data_sha256(W);W.copy_(C)
    floor=None;natural=None
    if row["target_is_eos"]:
        natural=float(_gaps(W,x,eos).min());floor=terminal_floor(natural)
        if floor is not None:history.append((row["index"],x.detach().clone(),floor))
    receipt.update(pair_index=pair_index,guard_indices=[i for i,_,_ in history if i!=row["index"]],
        new_terminal_margin=natural,new_terminal_floor=floor)
    row["projector_credit"]=dict(factor=receipt["scale"],requested_gain=gain,applied_gain=gain*receipt["scale"],
        feature=x.detach().cpu().tolist(),error=e.detach().cpu().tolist(),before_sha256=before,after_sha256=data_sha256(W),
        requested_update_norm=receipt["requested_update_norm"],applied_delta_norm=receipt["applied_delta_norm"],
        paired_guard=receipt)
    return receipt["requested_update_norm"],receipt["applied_delta_norm"]
