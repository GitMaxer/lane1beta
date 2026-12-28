"""Experimental fixed-budget full-vocabulary max-min local projector credit.

Deterministic CPU float64 pairwise Frank-Wolfe on a bounded dual simplex.
One explicit FP32 W-only correction only on a measured feasible witness.
No inference hook, native clock advance or modification of terminal policy.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

_MAX_ROWS=32
_MAX_CONSTRAINTS=256
_MAX_WEIGHTS=1_000_000

@dataclass(frozen=True)
class MaxMinPolicy:
    radius:float=2.
    margin:float=.15
    max_iterations:int=1024
    row_contract:str="paired"
    def __post_init__(self):
        if (type(self.radius) not in (int,float) or not math.isfinite(self.radius) or not 0<self.radius<=2.
            or type(self.margin) not in (int,float) or not math.isfinite(self.margin) or not .01<=self.margin<=1.
            or self.row_contract not in ("paired", "mixed", "diverse")
            or type(self.max_iterations) is not int or not 1<=self.max_iterations<=2048):
            raise ValueError("Bounded max-min credit policy")

def _validate(W,X,Y,T,policy):
    if (type(policy) is not MaxMinPolicy or any(type(t) is not torch.Tensor for t in (W,X,Y,T))
        or W.ndim!=2 or X.ndim!=2 or T.ndim!=2 or Y.ndim!=1 or W.shape[0]!=X.shape[1] or T.shape[1]!=W.shape[0]
        or len(X)!=len(Y) or not 2<=len(X)<=_MAX_ROWS or not 1<=len(T)<=_MAX_ROWS
        or (policy.row_contract=="paired" and len(X)%2)
        or W.numel()>_MAX_WEIGHTS or W.shape[1]<3 or len(X)*(W.shape[1]-1)>({"paired":_MAX_CONSTRAINTS,"mixed":512,"diverse":1024}[policy.row_contract])
        or any(t.device.type!="cpu" for t in (W,X,Y,T)) or any(t.dtype!=torch.float32 for t in (W,X,T)) or Y.dtype!=torch.long
        or any(not bool(torch.isfinite(t).all()) for t in (W,X,T))
        or bool(((Y<0)|(Y>=W.shape[1])).any()) or (policy.row_contract=="paired" and bool((Y[::2]==Y[1::2]).any()))
        or bool((X.norm(dim=1)<=1e-8).any() or (T.norm(dim=1)<=1e-8).any())):
        raise ValueError("Exact bounded paired native fit and terminal rows required")

def _dual_search(G,g,R,steps,*,initial=None):
    """Minimize g·λ+R sqrt(λᵀGλ) over simplex using pairwise exact 1-D search.

    Recompute Gλ at each step. A finite feasible simplex vector is an upper
    bound even when search is interrupted or not converged; no convergence claim.
    """
    n=len(g)
    if initial is None:lam=torch.full((n,),1./n,dtype=torch.float64)
    else:
        if (type(initial) is not torch.Tensor or initial.device.type!="cpu" or initial.dtype!=torch.float64
                or initial.shape!=(n,) or not bool(torch.isfinite(initial).all()) or bool((initial<0).any())
                or abs(float(initial.sum())-1)>1e-10):
            raise ValueError("Exact feasible dual simplex warm start required")
        lam=initial.detach().clone()
    reason="budget";done=0
    for it in range(steps):
        gl=G@lam;nn2=max(0.,float(lam@gl));nn=math.sqrt(nn2)
        if nn<=1e-14:
            reason="zero_dual_direction";break
        grad=g+(R/nn)*gl
        gap=float(lam@grad-grad.min())
        if gap<=1e-7:
            reason="gap";break
        toward=int(grad.argmin())
        support=torch.where(lam>1e-14)[0]
        away=int(support[int(grad[support].argmax())])
        if toward==away:
            reason="stationary_support";break
        cap=float(lam[away]);cross=float(gl[toward]-gl[away]);curve=max(0.,float(G[toward,toward]+G[away,away]-2*G[toward,away]))
        linear=float(g[toward]-g[away])
        def objective(h):
            return h*linear+R*math.sqrt(max(0.,nn2+2*h*cross+h*h*curve))
        def deriv(h):
            denom=math.sqrt(max(0.,nn2+2*h*cross+h*h*curve))
            return linear+R*(cross+h*curve)/denom if denom>1e-14 else None
        edge=deriv(cap)
        if edge is not None and edge<=0:step=cap
        else:
            lo,hi=0.,cap
            for _ in range(36):
                mid=(lo+hi)*.5;d=deriv(mid)
                if d is None:lo=hi=mid;break
                if d<0:lo=mid
                else:hi=mid
            step=min((0.,cap,lo,hi,(lo+hi)*.5),key=objective)
        if step<=1e-15:
            reason="line_search_stationary";break
        lam[away]-=step;lam[toward]+=step
        lam.clamp_min_(0);lam/=lam.sum()
        done=it+1
    if not bool(torch.isfinite(lam).all()) or bool((lam<0).any()) or abs(float(lam.sum())-1)>1e-10:
        raise RuntimeError("Invalid bounded dual simplex")
    return lam,done,reason

def solve(W,X,Y,T,policy=MaxMinPolicy()):
    """Return rounded candidate (only when feasible) and a numerical certificate.

    Fixed observed rows; bound conditional on exact terminal span projection.
    No unprotected candidate, no radius escalation, no heldout input.
    """
    _validate(W,X,Y,T,policy)
    w=W.double();x=X.double();t=T.double();R=float(policy.radius);m=float(policy.margin)
    _,s,Vh=torch.linalg.svd(t,full_matrices=False)
    rank=int((s>max(1e-10,float(s.max())*1e-7)).sum())
    Q=Vh[:rank].T.contiguous()
    xp=x-(x@Q)@Q.T
    z=x@w
    rr=[];yy=[];jj=[]
    for i,ti in enumerate(Y.tolist()):
        for j in range(W.shape[1]):
            if j!=ti:rr.append(i);yy.append(ti);jj.append(j)
    r=torch.tensor(rr,dtype=torch.long);a=torch.tensor(yy,dtype=torch.long);b=torch.tensor(jj,dtype=torch.long)
    g=z[r,a]-z[r,b]
    pre=float(g.min())
    # Matrix-free constraint Gram: inner products of rank-one rows.
    signs=((a[:,None]==a[None,:]).double()+(b[:,None]==b[None,:]).double()
           -(a[:,None]==b[None,:]).double()-(b[:,None]==a[None,:]).double())
    xx=xp@xp.T;G=xx[r[:,None],r[None,:]]*signs
    G=(G+G.T)*.5
    lam,iterations,reason=_dual_search(G,g,R,policy.max_iterations)
    e=torch.zeros((len(X),W.shape[1]),dtype=torch.float64)
    e.index_put_((r,a),lam,accumulate=True);e.index_put_((r,b),-lam,accumulate=True)
    dual=xp.T@e;nn=float(dual.norm());a0=float(lam@g);upper=a0+R*nn
    if not math.isfinite(upper):raise RuntimeError("Nonfinite numerical dual bound")
    delta=dual*(R*(1.-1e-6)/nn) if nn>1e-14 else torch.zeros_like(w)
    candidate=(w+delta).float()
    if not bool(torch.isfinite(candidate).all()):raise RuntimeError("Nonfinite rounded witness")
    actual=candidate.double()-w;actual_norm=float(actual.norm());drift=float((t@actual).abs().max())
    margins=(x@candidate.double())[r,a]-(x@candidate.double())[r,b]
    lower=float(margins.min())
    # Native decoder uses per-row FP32 matrix/vector product. Verify its
    # actual rounded arithmetic separately from the real-arithmetic bound.
    native_before=torch.stack([row@W for row in X])
    native_after=torch.stack([row@candidate for row in X])
    native_pre=float((native_before[r,a]-native_before[r,b]).min())
    native_lower=float((native_after[r,a]-native_after[r,b]).min())
    native_terminal_before=torch.stack([row@W for row in T])
    native_terminal_after=torch.stack([row@candidate for row in T])
    native_terminal_drift=float((native_terminal_after-native_terminal_before).abs().max())
    # Conservative guard around numerical bounds; no promotion via tolerance.
    if lower>upper+1e-5 and nn>1e-14:raise RuntimeError("Numerical primal-dual inconsistency")
    numerically_ok=actual_norm<=R and drift<=1e-5 and native_terminal_drift<=1e-5
    if min(pre,native_pre)>=m:
        status="already_satisfied";installed=None
    elif numerically_ok and min(lower,native_lower)>=m+1e-6:
        status="certified_feasible";installed=candidate
    elif upper<m-1e-5:
        status="certified_infeasible";installed=None
    else:
        status="unresolved_no_write";installed=None
    witness=[dict(row=i,target=ti,rival=j,weight=float(l)) for i,ti,j,l in zip(rr,yy,jj,lam.tolist(),strict=True) if l>1e-12]
    result=dict(status=status,radius=R,margin=m,iterations=iterations,search_reason=reason,constraints=len(rr),protected_rank=rank,
        original_min_margin=pre,rounded_primal_lower=lower,native_fp32_original_min_margin=native_pre,native_fp32_primal_lower=native_lower,dual_upper=upper,duality_gap=upper-lower,
        dual_a=a0,dual_b=nn,necessary_radius_at_margin=max(0.,(m-a0)/nn) if nn>1e-14 else None,
        rounded_candidate_norm=actual_norm,protected_terminal_max_logit_drift=drift,native_fp32_terminal_max_logit_drift=native_terminal_drift,terminal_guard_ok=bool(numerically_ok),
        projected_feature_energy_fraction=float(xp.square().sum()/x.square().sum()),
        row_target_margins=[float(margins[r==i].min()) for i in range(len(X))],
        simplex_weights=lam.tolist(),dual_support=witness,
        fit_rows=len(X),terminal_rows=len(T),certificate_conditional_on_frozen_features=True)
    return installed,result

def apply_certified_maxmin(core,*,policy,X,Y,T,bank_sha256,anchor_sha256,source_sha256,disposable=False):
    """One explicit atomic W-only write iff actual rounded fit witness passes."""
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop
    if (disposable is not True or _identity(core)!=anchor_sha256 or source_sha256!=runtime_source_sha256()
        or core._evaluation_depth or core.life.training_active or not loop.learning_enabled or getattr(loop,"mode",None)!="normal"
        or getattr(loop,"decoder_axis",None) is not None or not getattr(loop,"projector_updates_enabled",True)
        or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
        or data_sha256([X,Y,T])!=bank_sha256):
        raise ValueError("Exact idle disposable certified projector owner required")
    require_quiescent_prediction_credit(loop,"certified max-min source credit")
    def protected():
        state=core.export_runtime_state()
        state["spiking_language_loop"].pop("w_projector")
        return data_sha256(state)
    witness=protected();clock=int(core.chemistry.tick);updates=loop.total_updates
    before=loop.w_projector.detach().clone()
    candidate,receipt=solve(before,X,Y,T,policy)
    writes=int(candidate is not None)
    try:
        if candidate is not None:
            with torch.no_grad():loop.w_projector.copy_(candidate)
        if protected()!=witness or int(core.chemistry.tick)!=clock or loop.total_updates!=updates or data_sha256([X,Y,T])!=bank_sha256:
            raise RuntimeError("Certified max-min credit changed nonprojector state")
    except BaseException:
        with torch.no_grad():loop.w_projector.copy_(before)
        raise
    before_sha=data_sha256(before);after_sha=data_sha256(loop.w_projector)
    if not writes and before_sha!=after_sha:raise RuntimeError("Nonadmitted certified write changed W")
    return dict(**receipt,bank_sha256=bank_sha256,projector_before_sha256=before_sha,projector_after_sha256=after_sha,
        actual_projector_atomic_writes=writes,native_learn_batch_updates=0,physical_ticks=0,protected_exact=True)
