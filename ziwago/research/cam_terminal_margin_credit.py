"""Experimental fixed-budget terminal-margin preserving local projector credit.

No default inference/learning path. Full vocabulary fit and independently
observed known EOS rows; relative minimum EOS margin and absolute drift on
EVERY terminal logit. One explicit W-only write only on certified rounded
CPU/FP32 witness. No held inputs, no token masks, physical tick or native
learn_batch update. A frozen-feature certificate is not a transfer claim.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

from .cam_certified_maxmin_credit import _dual_search

_MAX_ROWS=32
_MAX_TERMINALS=8
_MAX_CONSTRAINTS=2048
_MAX_WEIGHTS=1_000_000
_MAX_VOCAB=64
_TOL=1e-6

@dataclass(frozen=True)
class TerminalMarginPolicy:
    radius:float=2.
    margin:float=.15
    terminal_fraction:float=.5
    terminal_drift_cap:float=1.5
    max_iterations:int=2048

    def __post_init__(self):
        values=(self.radius,self.margin,self.terminal_fraction,self.terminal_drift_cap)
        if (any(type(x) not in (int,float) or not math.isfinite(x) for x in values)
                or not 0<self.radius<=2 or not .15<=self.margin<=1
                or not .5<=self.terminal_fraction<=1
                or not 0<self.terminal_drift_cap<=1.5
                or type(self.max_iterations) is not int or not 1<=self.max_iterations<=8192):
            raise ValueError("Bounded terminal margin policy required")


def _validate(W,X,Y,T,eos,policy):
    if (type(policy) is not TerminalMarginPolicy or any(type(t) is not torch.Tensor for t in (W,X,Y,T))
            or W.ndim!=2 or X.ndim!=2 or Y.ndim!=1 or T.ndim!=2
            or W.shape[0]!=X.shape[1] or T.shape[1]!=W.shape[0]
            or not 2<=len(X)<=_MAX_ROWS or len(Y)!=len(X) or not 1<=len(T)<=_MAX_TERMINALS
            or W.numel()>_MAX_WEIGHTS or not 3<=W.shape[1]<=_MAX_VOCAB
            or (len(X)+len(T))*(W.shape[1]-1)+2*len(T)*W.shape[1]>_MAX_CONSTRAINTS
            or any(t.device.type!="cpu" for t in (W,X,Y,T))
            or any(t.dtype!=torch.float32 for t in (W,X,T)) or Y.dtype!=torch.long
            or any(t.requires_grad for t in (W,X,T))
            or any(not bool(torch.isfinite(t).all()) for t in (W,X,T))
            or bool(((Y<0)|(Y>=W.shape[1])).any())
            or type(eos) is not int or not 0<=eos<W.shape[1]
            or bool((X.norm(dim=1)<=1e-8).any() or (T.norm(dim=1)<=1e-8).any())):
        raise ValueError("Exact bounded native fit and observed terminal bank required")


def solve_terminal_margin(W,X,Y,T,eos,policy=TerminalMarginPolicy()):
    """Maximize minimum affine slack within fixed radius. Exact rank-one
    Gram, bounded pairwise dual search, conservative FP32 primal witness.

    For terminal t, require every EOS-vs-rival margin >= max(m,alpha times
    original minimum EOS margin), using the more conservative of FP64 and
    native FP32 starting floors; require every absolute logit drift <= cap.
    The original terminal must genuinely prefer EOS. No unconstrained mode.
    """
    _validate(W,X,Y,T,eos,policy)
    w=W.double();x=X.double();t=T.double();allx=torch.cat((x,t));v=W.shape[1]
    R=float(policy.radius);m=float(policy.margin);alpha=float(policy.terminal_fraction);D=float(policy.terminal_drift_cap)
    rivals=[j for j in range(v) if j!=eos]
    z=x@w;zT=t@w
    native_X0=torch.stack([row@W for row in X]);native_T0=torch.stack([row@W for row in T])
    original_t=zT[:,eos]-zT[:,rivals].max(1).values
    native_original_t=(native_T0[:,eos]-native_T0[:,rivals].max(1).values).double()
    if not bool(torch.isfinite(native_X0).all() and torch.isfinite(native_T0).all()) or min(float(original_t.min()),float(native_original_t.min()))<=_TOL:
        raise ValueError("Only naturally EOS-winning terminal rows may be guarded")
    floors=(alpha*torch.maximum(original_t,native_original_t)).clamp_min(m)
    rr=[];vs=[];gg=[];kind=[]
    # Stable row order is part of the certificate format.
    for i,y in enumerate(Y.tolist()):
        for j in range(v):
            if j==y:continue
            u=torch.zeros(v,dtype=torch.float64);u[y]=1;u[j]=-1
            rr.append(i);vs.append(u);gg.append(float(z[i,y]-z[i,j]-m));kind.append(0)
    for k in range(len(T)):
        for j in rivals:
            u=torch.zeros(v,dtype=torch.float64);u[eos]=1;u[j]=-1
            rr.append(len(X)+k);vs.append(u);gg.append(float(zT[k,eos]-zT[k,j]-floors[k]));kind.append(1)
        for j in range(v):
            for sign in (-1,1):
                u=torch.zeros(v,dtype=torch.float64);u[j]=sign
                rr.append(len(X)+k);vs.append(u);gg.append(D);kind.append(2)
    r=torch.tensor(rr,dtype=torch.long);U=torch.stack(vs);g=torch.tensor(gg,dtype=torch.float64)
    G=(allx@allx.T)[r[:,None],r[None,:]]*(U@U.T)
    G=(G+G.T)*.5
    if not bool(torch.isfinite(G).all() and torch.isfinite(g).all()):raise ValueError("Nonfinite bounded margin geometry")
    lam,it,reason=_dual_search(G,g,R,policy.max_iterations)
    e=torch.zeros((len(allx),v),dtype=torch.float64);e.index_add_(0,r,U*lam[:,None])
    dual=allx.T@e;nn=float(dual.norm());a0=float(lam@g);upper=a0+R*nn
    delta=dual*(R*(1.-1e-6)/nn) if nn>1e-14 else torch.zeros_like(w)
    candidate=(w+delta).float()
    if not math.isfinite(upper) or not bool(torch.isfinite(candidate).all()):raise RuntimeError("Nonfinite terminal-margin certificate")
    actual=candidate.double()-w;actual_norm=float(actual.norm())
    true_slacks=g+((allx@actual)[r]*U).sum(1)
    lower=float(true_slacks.min())
    nx=torch.stack([row@candidate for row in X]);nt=torch.stack([row@candidate for row in T])
    if not bool(torch.isfinite(nx).all() and torch.isfinite(nt).all()):raise RuntimeError("Nonfinite native margin witness")
    def fit_min(logits):
        return min(float(logits[i,y]-logits[i,j]) for i,y in enumerate(Y.tolist()) for j in range(v) if j!=y)
    native_fit=fit_min(nx)
    native_t=(nt[:,eos]-nt[:,rivals].max(1).values).double()
    native_td=float((nt-native_T0).abs().max())
    true_t=(t@candidate.double());true_t_margin=true_t[:,eos]-true_t[:,rivals].max(1).values
    true_td=float((t@actual).abs().max())
    native_lower=min(native_fit-m,float((native_t-floors).min()),D-native_td)
    original_native_lower=min(fit_min(native_X0)-m,float((native_original_t-floors).min()),D)
    if lower>upper+1e-5 and nn>1e-14:raise RuntimeError("Numerical primal-dual inconsistency")
    numerically_ok=actual_norm<=R and true_td<=D and native_td<=D and min(lower,native_lower)>=_TOL
    if min(float(g.min()),original_native_lower)>=0:
        status="already_satisfied";installed=None
    elif numerically_ok:
        status="certified_feasible";installed=candidate
    elif upper<-1e-5:
        status="certified_infeasible";installed=None
    else:
        status="unresolved_no_write";installed=None
    masses=[sum(float(l) for k,l in zip(kind,lam.tolist(),strict=True) if k==z) for z in range(3)]
    result=dict(status=status,certificate_kind="terminal_margin_drift_v1",radius=R,margin=m,terminal_fraction=alpha,terminal_drift_cap=D,
        eos_col=eos,iteration_budget=policy.max_iterations,iterations=it,search_reason=reason,constraints=len(r),fit_rows=len(X),terminal_rows=len(T),
        original_min_slack=float(g.min()),dual_upper=upper,rounded_primal_lower=lower,native_fp32_primal_lower=native_lower,
        duality_gap=upper-lower,dual_a=a0,dual_b=nn,rounded_candidate_norm=actual_norm,
        simplex_weights=lam.tolist(),dual_mass_by_constraint_family=dict(fit=masses[0],terminal_margin=masses[1],terminal_drift=masses[2]),
        native_fp32_fit_margin=native_fit,terminal_original_margins=original_t.tolist(),native_original_terminal_margins=native_original_t.tolist(),
        terminal_required_margins=floors.tolist(),terminal_rounded_margins=true_t_margin.tolist(),native_fp32_terminal_margins=native_t.tolist(),
        protected_terminal_max_logit_drift=true_td,native_fp32_terminal_max_logit_drift=native_td,terminal_guard_ok=bool(numerically_ok),
        certificate_conditional_on_frozen_features=True)
    return installed,result


def apply_terminal_margin(core,*,policy,X,Y,T,bank_sha256,anchor_sha256,source_sha256,disposable=False):
    """Atomic candidate installation iff strict frozen-feature witness passes."""
    from ziwago.organism.evaluation_ownership import require_evaluation_access
    require_evaluation_access(core)
    from .cam_scope_lease import require_retrieval_scope_access
    require_retrieval_scope_access()
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop
    if (disposable is not True or _identity(core)!=anchor_sha256 or source_sha256!=runtime_source_sha256()
            or core._evaluation_depth or core.life.training_active or not loop.learning_enabled or getattr(loop,"mode",None)!="normal"
            or getattr(loop,"decoder_axis",None) is not None or not getattr(loop,"projector_updates_enabled",True)
            or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
            or data_sha256([X,Y,T])!=bank_sha256):
        raise ValueError("Exact idle disposable terminal-margin projector owner required")
    require_quiescent_prediction_credit(loop,"certified terminal-margin source credit")
    eos=loop.token_to_col.get(core.eos_token_id)
    def protected():
        state=core.export_runtime_state()
        state["spiking_language_loop"].pop("w_projector")
        return data_sha256(state)
    witness=protected();clock=int(core.chemistry.tick);updates=loop.total_updates
    before=loop.w_projector.detach().clone()
    candidate,receipt=solve_terminal_margin(before,X,Y,T,eos,policy)
    writes=int(candidate is not None)
    try:
        if candidate is not None:
            with torch.no_grad():loop.w_projector.copy_(candidate)
            if not torch.equal(loop.w_projector,candidate):raise RuntimeError("Rounded terminal-margin installation mismatch")
        if protected()!=witness or int(core.chemistry.tick)!=clock or loop.total_updates!=updates or data_sha256([X,Y,T])!=bank_sha256:
            raise RuntimeError("Certified terminal-margin credit changed nonprojector state")
    except BaseException:
        with torch.no_grad():loop.w_projector.copy_(before)
        raise
    before_sha=data_sha256(before);after_sha=data_sha256(loop.w_projector)
    if not writes and before_sha!=after_sha:raise RuntimeError("Nonadmitted certified write changed W")
    return dict(**receipt,bank_sha256=bank_sha256,projector_before_sha256=before_sha,projector_after_sha256=after_sha,
        actual_projector_atomic_writes=writes,native_learn_batch_updates=0,physical_ticks=0,protected_exact=True)
