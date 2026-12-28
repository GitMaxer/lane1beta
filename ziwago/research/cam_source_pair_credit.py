"""Experimental, explicit offline local projector correction on actual source-bound rows.

Not a native learn_batch event: atomic W-only write, zero physical ticks. No
runtime hook, no inference target, no changes to native decoding or theta.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch

MODES=("ce","eos","source_pair","shuffled_pair")

@dataclass(frozen=True)
class SourcePairPolicy:
    mode:str
    radius:float=2.
    margin:float=.15
    def __post_init__(self):
        if self.mode not in MODES or type(self.radius) not in (int,float) or not math.isfinite(self.radius) or not 0<self.radius<=2 or type(self.margin) not in (int,float) or not math.isfinite(self.margin) or not 0<=self.margin<=1:
            raise ValueError("Bounded explicit source credit policy")

def proposal(W,x,y,terminal,eos,policy):
    """Fixed-budget paired logistic margin direction, projected off terminal span."""
    if (type(policy) is not SourcePairPolicy or any(type(t) is not torch.Tensor for t in (W,x,y,terminal))
        or W.ndim!=2 or x.ndim!=2 or terminal.ndim!=2 or y.ndim!=1
        or W.shape[0]!=x.shape[1] or terminal.shape[1]!=W.shape[0] or len(x)!=len(y)
        or not 2<=len(x)<=32 or len(x)%2 or not 1<=len(terminal)<=32 or W.numel()>1000000
        or any(t.device.type!="cpu" for t in (W,x,y,terminal)) or any(t.dtype!=torch.float32 for t in (W,x,terminal))
        or y.dtype!=torch.long or type(eos) is not int or not 0<=eos<W.shape[1] or W.shape[1]<3
        or any(not bool(torch.isfinite(t).all()) for t in (W,x,terminal))
        or bool(((y<0)|(y>=W.shape[1])|(y==eos)).any()) or bool((y[::2]==y[1::2]).any())
        or bool((x.norm(dim=1)<=1e-8).any() or (terminal.norm(dim=1)<=1e-8).any())):
        raise ValueError("Exact finite paired native features and protected terminal observations required")
    X=x.double();T=terminal.double();Wd=W.double()
    _,s,Vh=torch.linalg.svd(T,full_matrices=False)
    rank=int((s>max(1e-10,float(s.max())*1e-7)).sum())
    Q=Vh[:rank].T.contiguous()
    def protect(D):return D-Q@(Q.T@D)
    def unit(D):
        n=float(D.norm())
        if not math.isfinite(n) or n<=1e-10:raise ValueError("Degenerate protected source-credit direction")
        return D/n,n
    Z=X@Wd;ce=-torch.softmax(Z,dim=1);ce[torch.arange(len(X)),y]+=1.
    eos_error=torch.zeros_like(Z);content_error=torch.zeros_like(Z);pair_error=torch.zeros_like(Wd)
    rivals=[];orient=[]
    for i,t in enumerate(y.tolist()):
        scores=Z[i].clone();scores[[t,eos]]=-torch.inf;rival=int(scores.argmax());rivals.append(rival)
        for err,neg in ((eos_error,eos),(content_error,rival)):
            strength=torch.sigmoid(policy.margin-(Z[i,t]-Z[i,neg]))
            err[i,t]=strength;err[i,neg]=-strength
    for i in range(0,len(X),2):
        a,b=y[i:i+2].tolist();dx=X[i]-X[i+1];contrast=(Z[i,a]-Z[i,b])-(Z[i+1,a]-Z[i+1,b]);orient.append(float(contrast))
        direction=torch.zeros(W.shape[1],dtype=torch.float64);direction[a]=1.;direction[b]=-1.
        pair_error+=torch.outer(dx,direction)*torch.sigmoid(policy.margin-contrast)
    common=protect(X.T@(eos_error+content_error));paired=protect(pair_error)
    common_n=float(common.norm());pair_n=float(paired.norm())
    if policy.mode=="ce":direction=protect(X.T@ce)
    elif policy.mode=="eos":direction=protect(X.T@eos_error)
    else:
        u,_=unit(common);v,_=unit(paired)
        direction=u+(v if policy.mode=="source_pair" else -v)
    direction,raw_norm=unit(direction)
    # Same fixed Frobenius endpoint budget, checked after actual FP32 rounding.
    delta=direction*policy.radius;candidate=(Wd+delta).float()
    if not bool(torch.isfinite(candidate).all()):raise RuntimeError("Rounded source-credit update not finite")
    actual=candidate.double()-Wd;norm=float(actual.norm())
    drift=float((T@actual).abs().max())
    if abs(norm-policy.radius)>1e-5 or drift>1e-5:raise RuntimeError("Rounded source-credit budget/terminal protection breached")
    return candidate,dict(mode=policy.mode,radius=policy.radius,actual_norm=norm,protected_terminal_max_logit_drift=drift,protected_rank=rank,
        raw_direction_norm=raw_norm,common_norm=common_n,paired_norm=pair_n,content_rivals=rivals,pre_pair_orientation=orient,train_rows=len(X),terminal_rows=len(T))

def apply_source_pair_credit(core,*,policy,x,y,terminal,bank_sha256,anchor_sha256,source_sha256,disposable=False):
    """Atomic explicit research-only W correction with exact nonprojector witness."""
    from .cam_stepwise import _identity
    from .cam_projector_replay import _protected
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.cortex.spiking_language import require_quiescent_prediction_credit
    loop=core.spiking_language_loop
    if (disposable is not True or _identity(core)!=anchor_sha256 or source_sha256!=runtime_source_sha256()
        or core._evaluation_depth or core.life.training_active or not loop.learning_enabled or getattr(loop,"mode",None)!="normal"
        or getattr(loop,"decoder_axis",None) is not None or not getattr(loop,"projector_updates_enabled",True)
        or getattr(loop,"projector_optimizer","sgd")!="sgd" or getattr(loop,"projector_weight_decay",0.)!=0.
        or data_sha256([x,y,terminal])!=bank_sha256):
        raise ValueError("Exact idle disposable source-conditioned projector owner required")
    require_quiescent_prediction_credit(loop,"source-conditioned projector-only correction")
    witness=_protected(core);clock=int(core.chemistry.tick);updates=loop.total_updates
    before=loop.w_projector.detach().clone()
    candidate,receipt=proposal(before,x,y,terminal,loop.token_to_col[core.eos_token_id],policy)
    try:
        with torch.no_grad():loop.w_projector.copy_(candidate)
        if _protected(core)!=witness or int(core.chemistry.tick)!=clock or loop.total_updates!=updates or data_sha256([x,y,terminal])!=bank_sha256:
            raise RuntimeError("Source credit changed nonprojector state")
    except BaseException:
        with torch.no_grad():loop.w_projector.copy_(before)
        raise
    return dict(**receipt,bank_sha256=bank_sha256,projector_before_sha256=data_sha256(before),projector_after_sha256=data_sha256(loop.w_projector),physical_ticks=0,native_learn_batch_updates=0,actual_projector_atomic_writes=1,protected_exact=True)
