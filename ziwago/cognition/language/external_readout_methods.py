"""Method-independent fitting of the native decoder on fixed captured features.

Two alternative objectives: anchor-centred ridge (exact dual/primal solve,
then optional norm projection), and projected Adam with optional source-logit
self-distillation. The source teacher is the fixed native SLL, not an external
LLM. Neither method modifies the live decoder, chemistry, Mesh or vocabulary.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from .external_readout import ExternalReadoutResult, fit_external_readout

METHODS = ("sgd", "ridge", "adam")
RULES = {"ridge": "readout_anchor_centered_ridge_v1", "adam": "readout_projected_adam_distill_v1"}


def _rows(loop, features, targets, event_mask):
    source = loop.w_projector
    ids = list(loop.token_ids)
    if (not torch.is_tensor(source) or not source.is_floating_point() or source.ndim != 2
            or source.shape != (loop.d_features, len(ids)) or len(ids) < 2
            or len(set(ids)) != len(ids) or any(type(t) is not int or t < 0 for t in ids)
            or loop.token_to_col != {t: i for i,t in enumerate(ids)} or not torch.isfinite(source).all()):
        raise ValueError("Invalid fixed decoder source")
    if (not torch.is_tensor(features) or not features.is_floating_point() or features.ndim not in (2,3)
            or features.shape[-1] != loop.d_features or not torch.is_tensor(targets)
            or targets.dtype != torch.long or not torch.is_tensor(event_mask) or event_mask.dtype != torch.bool
            or targets.shape != features.shape[:-1] or event_mask.shape != targets.shape):
        raise ValueError("Invalid feature, target or event-mask shapes")
    keep = event_mask.reshape(-1)
    y_ids = targets.reshape(-1)[keep.to(targets.device)].tolist()
    if not y_ids or any(t not in loop.token_to_col for t in y_ids):
        raise ValueError("No valid in-vocabulary event training positions")
    x = features.reshape(-1,loop.d_features)[keep.to(features.device)].to(device=source.device,dtype=torch.float32)
    with torch.autocast(device_type=source.device.type, enabled=False):
        x = loop.decoder_input(x).detach()
    if not torch.isfinite(x).all() or bool((x.abs().amax(dim=1) <= 0).any()):
        raise ValueError("Missing or non-finite native decoder evidence")
    y = torch.tensor([loop.token_to_col[t] for t in y_ids],device=source.device,dtype=torch.long)
    return source, x, y


def _project(w, corridor):
    if corridor is None:
        return w
    low, high = map(float,corridor)
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
        raise ValueError("Invalid norm corridor")
    norms = w.norm(dim=0)
    if bool((norms <= 0).any()):
        raise ValueError("Cannot project a zero column into positive corridor")
    return w * (norms.clamp(low,high)/norms)


def _report(source, w, method, positions, active, corridor, details):
    value = w.detach().to(source)
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite candidate")
    norms = value.float().norm(dim=0)
    if corridor is not None:
        low, high = corridor
        atol = 8*torch.finfo(value.dtype).eps*high
        if bool(((norms < low-atol)|(norms > high+atol)).any()):
            raise ValueError("Receiver dtype cannot represent corridor")
    return ExternalReadoutResult(value, {"learning_rule_id":RULES[method],
        "live_refinement_mode":"chemistry_gain_only", "method":method,
        "scope":"fixed native decoder candidate; no live import", "positions":positions,
        "event_positions":active, "masked_positions":positions-active,
        "norm_corridor_requested":list(corridor) if corridor is not None else None,
        "norm_min":float(norms.min()), "norm_max":float(norms.max()),
        "dtype":str(value.dtype), "device":str(value.device),
        "projector_delta_l2":float((value.float()-source.float()).norm()),
        "sequential_learning_parity_claimed":False, **details})


@torch.no_grad()
def fit_ridge(loop, features, targets, event_mask, *, ridge=.1, margin=1.,
              norm_corridor=(1.,1.), max_workspace_bytes=128<<20):
    """Solve ||X(W-W0) - (Y-XW0)||² + n*ridge*||W-W0||² exactly.

    Y encodes centered one-hot logits of magnitude `margin`. No candidate fit
    uses heldout rows. Dual n×n solve if n<d, primal d×d otherwise; float64 for
    numerical stability, blocked over vocabulary to avoid a full N×V target.
    Norm projection changes the optimum; both objectives are reported on the
    final candidate via generic scoring, never called exact after projection.
    """
    if not math.isfinite(ridge) or ridge <= 0 or not math.isfinite(margin) or margin <= 0:
        raise ValueError("Positive finite ridge and margin required")
    source,x,y = _rows(loop,features,targets,event_mask)
    n,d=x.shape; vocab=source.shape[1]
    dim=min(n,d)
    if type(max_workspace_bytes) is not int or max_workspace_bytes < 4*dim*dim*8:
        raise ValueError("Ridge factor exceeds workspace budget")
    # Float64 solve can be CPU or CUDA. MPS lacks float64: explicit failure,
    # not silent device fallback that would falsify timing.
    work=x.double(); dual=n<d
    gram=work@work.T if dual else work.T@work
    gram.diagonal().add_(n*ridge)
    factor=torch.linalg.cholesky(gram)
    w=source.detach().float().clone()
    chunk=min(vocab,(max_workspace_bytes-3*dim*dim*8)//(8*max(1,3*n+3*d)))
    if chunk<1: raise ValueError("No ridge column workspace")
    for start in range(0,vocab,chunk):
        end=min(start+chunk,vocab)
        base=source[:,start:end].double()
        residual=(work@base).neg_().sub_(margin/vocab)
        valid=(y>=start)&(y<end)
        rows=torch.nonzero(valid).flatten()
        residual[rows,y[rows]-start]+=margin
        rhs=residual if dual else work.T@residual
        solution=torch.cholesky_solve(rhs,factor)
        delta=work.T@solution if dual else solution
        w[:,start:end]=(base+delta).float()
    unprojected_delta=float((w-source.float()).norm())
    w=_project(w,norm_corridor)
    return _report(source,w,"ridge",targets.numel(),n,norm_corridor,
        {"ridge":float(ridge),"target_margin":float(margin),"solve":"dual" if dual else "primal",
         "factor_dimension":dim,"vocab_block":chunk,"preprojection_delta_l2":unprojected_delta,
         "exact_unprojected_objective":True,"exact_after_projection":norm_corridor is None})


class _SourceTeacherKL(torch.autograd.Function):
    """Temperature-squared KL with centered dense logits and direct residual.

    A source-teacher identical to the student has exactly zero logit residual,
    avoiding cancellation in softmax backward amplified by very large features.
    """
    @staticmethod
    def forward(ctx,student,teacher,temperature):
        from .trace_dual_ce import _scaled_difference
        scale=1./temperature
        sl=F.log_softmax(_scaled_difference(student,student.max(-1,keepdim=True).values,scale),dim=-1)
        tl=F.log_softmax(_scaled_difference(teacher,teacher.max(-1,keepdim=True).values,scale),dim=-1)
        ps=sl.exp();pt=tl.exp()
        terms=torch.where(pt>0,tl-sl,0.)
        value=(pt*terms).sum(-1).mean()*(temperature*temperature)
        if not bool(torch.isfinite(value)):
            raise ValueError("Unrepresentable source-teacher KL")
        ctx.save_for_backward(ps,pt)
        ctx.factor=temperature/len(student)
        return value

    @staticmethod
    def backward(ctx,grad):
        ps,pt=ctx.saved_tensors
        return (ps-pt)*(ctx.factor*grad),None,None


def fit_adam(loop,features,targets,event_mask,*,epochs=10,batch_size=32,learning_rate=.03,
             anchor_strength=.01,distill=.1,temperature=2.,norm_corridor=(1.,1.),max_logits_bytes=32<<20):
    """Projected Adam on hard targets plus source-teacher KL on same rows.

    Distillation preserves source logit contrasts where compatible with the new
    labels. It is not external teacher supervision and adds no language model.
    Optimizer state is intentionally not exported to live learning.
    """
    if any(type(v) is not int or v<1 for v in (epochs,batch_size,max_logits_bytes)):
        raise ValueError("Positive integer epochs, batch_size and workspace required")
    if (any(not math.isfinite(v) for v in (learning_rate,anchor_strength,distill,temperature))
            or learning_rate<=0 or anchor_strength<0 or not 0<=distill<=1 or temperature<=0):
        raise ValueError("Invalid optimizer settings")
    with torch.no_grad():
        source,x,y=_rows(loop,features,targets,event_mask)
    base=source.detach().float(); n=len(x); vocab=source.shape[1]
    if distill and not torch.finfo(torch.float32).tiny<=temperature<=math.sqrt(torch.finfo(torch.float32).max):
        raise ValueError("Source distillation temperature outside working precision")
    effective=min(batch_size,n,max_logits_bytes//(4*vocab*8))
    if effective<1: raise ValueError("Logit workspace too small")
    with torch.enable_grad(), torch.autocast(device_type=source.device.type, enabled=False):
        w=base.clone().requires_grad_()
        opt=torch.optim.Adam([w],lr=learning_rate)
        losses=[]
        for _ in range(epochs):
            total=0.
            for i in range(0,n,effective):
                xb=x[i:i+effective]; labels=y[i:i+effective]
                logits=xb@w
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Nonfinite adaptive logits")
                loss=(1-distill)*F.cross_entropy(logits,labels) if distill<1. else None
                if distill:
                    teacher=xb@base
                    if not bool(torch.isfinite(teacher).all()):
                        raise ValueError("Nonfinite source-teacher logits")
                    kl=distill*_SourceTeacherKL.apply(logits,teacher,float(temperature))
                    loss=kl if loss is None else loss+kl
                if anchor_strength:
                    loss=loss+(.5*anchor_strength)*(w-base).square().sum()
                if not torch.isfinite(loss): raise ValueError("Nonfinite adaptive objective")
                opt.zero_grad(set_to_none=True); loss.backward()
                if not bool(torch.isfinite(w.grad).all()):
                    raise ValueError("Nonfinite adaptive gradient")
                opt.step()
                with torch.no_grad():
                    w.copy_(_project(w,norm_corridor))
                    if not bool(torch.isfinite(w).all() and torch.isfinite(opt.state[w]["exp_avg_sq"]).all()):
                        raise ValueError("Nonfinite adaptive candidate or Adam second moment")
                total+=float(loss.detach())*len(xb)
            losses.append(total/n)
    return _report(source,w,"adam",targets.numel(),n,norm_corridor,
        {"epochs":epochs,"effective_batch_size":effective,"learning_rate":learning_rate,
         "anchor_strength":anchor_strength,"source_distillation_weight":distill,
         "temperature":temperature,"epoch_objectives_at_step_weights":losses})


def fit_method(method,loop,features,targets,event_mask,*,epochs=4,batch_size=16,learning_rate=.1,
               anchor_strength=0.,ridge=.1,margin=1.,distill=.1,temperature=2.,norm_corridor=(1.,1.)):
    if method=="ridge":
        return fit_ridge(loop,features,targets,event_mask,ridge=ridge,margin=margin,norm_corridor=norm_corridor)
    if method=="adam":
        return fit_adam(loop,features,targets,event_mask,epochs=epochs,batch_size=batch_size,
                        learning_rate=learning_rate,anchor_strength=anchor_strength,distill=distill,
                        temperature=temperature,norm_corridor=norm_corridor)
    if method=="sgd":
        return fit_external_readout(loop,features,targets,event_mask,epochs=epochs,batch_size=batch_size,
                                    learning_rate=learning_rate,anchor_strength=anchor_strength,norm_corridor=norm_corridor)
    raise ValueError("Unknown readout method")
