"""Research-only hard retained-source score constraints with folded ridge update.

Protect only actually observed source coordinates, not arbitrary future prompts.
No claim of native free-rollout equivalence, source truth, or global unlearning.
"""
from __future__ import annotations
import math,torch
from ziwago.organism.trainer_handoff import data_sha256
from .weighted_teacher_ledger import FoldedWeightedProjector

@torch.no_grad()
def anchored_revision(reference,old_rows,current_rows,new_rows,new_targets,*,weights=None,ridge=.01,rcond=1e-10,anchor_tolerance=1e-5):
    if (type(reference) is not FoldedWeightedProjector or not math.isfinite(ridge) or ridge<=0 or not 0<rcond<1 or not 0<anchor_tolerance<1):
        raise ValueError("invalid anchored revision policy")
    ds=reference.values.shape[0];vocab=reference.vocab;v=len(vocab)
    if (type(old_rows) is not torch.Tensor or type(current_rows) is not torch.Tensor or type(new_rows) is not torch.Tensor or old_rows.ndim!=2 or old_rows.shape!=current_rows.shape or new_rows.ndim!=2 or old_rows.shape[1]!=ds or new_rows.shape[1]!=ds or not len(old_rows) or not len(new_rows)
        or any(x.device.type!="cpu" or not bool(torch.isfinite(x).all()) for x in (old_rows,current_rows,new_rows)) or new_targets.shape!=(len(new_rows),) or not set(new_targets.tolist())<=set(vocab)):
        raise ValueError("invalid native anchor/new coordinates")
    if weights is None:weights=torch.ones(len(new_rows),dtype=torch.float64)
    if weights.shape!=(len(new_rows),) or weights.dtype!=torch.float64 or weights.device.type!="cpu" or not bool(torch.isfinite(weights).all() and (weights>0).all()):raise ValueError("invalid new row weights")
    d=reference.values.dtype
    old_support=reference.support.tolist()
    targets=torch.tensor([vocab.index(i) for i in new_targets.tolist()],dtype=torch.int64)
    support=torch.tensor(sorted(set(old_support)|set(targets.tolist())),dtype=torch.int64);k=len(support)
    w0=reference.common.double()[:,None].expand(-1,k+1).clone()
    for j,i in enumerate(old_support):w0[:,int(torch.searchsorted(support,torch.tensor(i)))]=reference.values[:,j].double()
    r=current_rows.double();a=new_rows.double();old=old_rows.double();b=old@w0
    u,s,vh=torch.linalg.svd(r,full_matrices=False)
    valid=s>s[0]*rcond if len(s) else torch.zeros(0,dtype=torch.bool)
    if not bool(valid.any()):raise ValueError("zero-rank native anchor")
    pinv=(vh[valid].T/s[valid])@u[:,valid].T
    # Minimal shift to translate actual retained observed scores across current
    # feature drift, then use only orthogonal complement of current anchors.
    wc=w0+pinv@(b-r@w0);base_err=float((r@wc-b).abs().max())
    scale=max(1.,float(b.abs().max()))
    if base_err>anchor_tolerance*scale:raise ValueError("infeasible source score constraints")
    q=a-(a@pinv)@r
    rhs=torch.full((len(a),k+1),-1/v,dtype=torch.float64)
    rhs[torch.arange(len(a)),torch.searchsorted(support,targets)]+=1
    sw=weights.sqrt()[:,None];q=q*sw;residual=(rhs-a@wc)*sw
    gram=q@q.T;gram.diagonal().add_(ridge)
    delta=q.T@torch.cholesky_solve(residual,torch.linalg.cholesky(gram));w=(wc+delta).to(d)
    if not bool(torch.isfinite(w).all()):raise ValueError("nonfinite anchored revision")
    fp64_err=float((r@(wc+delta)-b).abs().max());rounded_err=float((r@w.double()-b).abs().max())
    if rounded_err>anchor_tolerance*scale:raise ValueError("rounded source score constraints violated")
    f=FoldedWeightedProjector(vocab,support,w[:,:k].contiguous(),w[:,k].contiguous(),data_sha256((reference.source_sha256,old_rows,current_rows,new_rows,new_targets,weights,ridge,rcond,anchor_tolerance)))
    report=dict(anchor_rows=len(r),anchor_rank=int(valid.sum()),new_rows=len(a),protected_source_scale=scale,base_constraint_error=base_err,fp64_constraint_error=fp64_err,rounded_constraint_error=rounded_err,new_residual=float(((a@w.double()-rhs)*sw).square().sum()),new_raw_ideal_residual=float(residual.square().sum()),folded_bytes=f.tensor_bytes(),execution_permitted=False)
    return f,report

@torch.no_grad()
def soft_anchored_revision(reference,old_rows,current_rows,new_rows,new_targets,*,retention_weight=1.,ridge=.01,energy_balance=False):
    """Finite penalty on actual paired retained logits; not hard preservation.

    Delta shrunk around W0, full vocabulary represented by union plus absent
    column. Optional source-only total feature-energy scaling, frozen before
    reserve evaluation. Returns measured constraint drift, not a certificate.
    """
    if type(reference) is not FoldedWeightedProjector or not math.isfinite(retention_weight) or retention_weight<0 or not math.isfinite(ridge) or ridge<=0:raise ValueError("invalid soft anchor policy")
    ds=reference.values.shape[0];vocab=reference.vocab;v=len(vocab)
    if (old_rows.ndim!=2 or old_rows.shape!=current_rows.shape or new_rows.ndim!=2 or old_rows.shape[1]!=ds or new_rows.shape[1]!=ds or not len(old_rows) or not len(new_rows)
        or any(x.device.type!="cpu" or not bool(torch.isfinite(x).all()) for x in (old_rows,current_rows,new_rows)) or new_targets.shape!=(len(new_rows),) or not set(new_targets.tolist())<=set(vocab)):raise ValueError("invalid actual soft source rows")
    r=current_rows.double();a=new_rows.double();o=old_rows.double();mu=float(retention_weight)
    if energy_balance:
        energy=float(r.square().sum())
        if energy<=0:raise ValueError("zero retained source energy")
        mu*=float(a.square().sum())/energy
    if not math.isfinite(mu):raise ValueError("invalid retention energy scale")
    targets=torch.tensor([vocab.index(t) for t in new_targets.tolist()],dtype=torch.int64);old_support=reference.support.tolist()
    support=torch.tensor(sorted(set(old_support)|set(targets.tolist())),dtype=torch.int64);k=len(support)
    w0=reference.common.double()[:,None].expand(-1,k+1).clone()
    for j,i in enumerate(old_support):w0[:,int(torch.searchsorted(support,torch.tensor(i)))]=reference.values[:,j].double()
    b=o@w0;rhs=torch.full((len(a),k+1),-1/v,dtype=torch.float64);rhs[torch.arange(len(a)),torch.searchsorted(support,targets)]+=1
    scale=math.sqrt(mu);q=torch.cat((r*scale,a));y=torch.cat(((b-r@w0)*scale,rhs-a@w0))
    gram=q@q.T;gram.diagonal().add_(ridge);delta=q.T@torch.cholesky_solve(y,torch.linalg.cholesky(gram));w=(w0+delta).to(reference.values.dtype)
    if not bool(torch.isfinite(w).all()):raise ValueError("nonfinite soft anchor")
    f=FoldedWeightedProjector(vocab,support,w[:,:k].contiguous(),w[:,k].contiguous(),data_sha256((reference.source_sha256,old_rows,current_rows,new_rows,new_targets,mu,ridge)))
    report=dict(anchor_rows=len(r),new_rows=len(a),retention_weight=mu,energy_balance=bool(energy_balance),retained_max_score_error=float((r@w.double()-b).abs().max()),new_residual=float((a@w.double()-rhs).square().sum()),folded_bytes=f.tensor_bytes(),execution_permitted=False)
    return f,report
