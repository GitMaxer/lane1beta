"""Frozen actual eligibility weighted certificate for ternary Mesh transport.

This bounds one dwell's local proposed edge change, not the evolving learner.
Conservative row gate rejects branch uncertainty or excessive normalized drift.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import math,base64
import torch

_SCOPE=ContextVar("cam_mesh_weighted_certificate",default=None)

def _audit_tensor(t):
    # Source evidence is an offline audit receipt, not transport payload.
    a=t.detach().cpu().contiguous().numpy()
    return dict(shape=list(t.shape),dtype=str(t.dtype),data=base64.b64encode(a.tobytes()).decode("ascii"))

def _linear_bound(base,targets,credit,q,zonal_or_rec,samples,lr,mod,denom,scale,recurrent):
    # Actual coefficient arrays before native mask, including actual per-tick
    # dopamine and optional NMDA; double for conservative analysis only.
    A=[];dense=torch.zeros_like(base);quant=torch.zeros_like(base)
    magnitude=torch.zeros_like(base,dtype=torch.float64)
    for t,(elig,chem) in enumerate(zip(zonal_or_rec,samples,strict=True)):
        da=max(.25,min(2.,.5+chem.da_phasic));gain=chem.nmda_gain if recurrent else 1.
        coef=lr*mod*da*gain
        A.append(elig.double()*(coef/denom))
        dense.add_(coef*elig*credit[t][targets],alpha=1./denom)
        quant.add_(coef*elig*q[t][targets],alpha=1./denom)
        magnitude.add_(A[-1].abs()*(credit[t][targets].double().abs()+q[t][targets].double().abs()))
    # Summation by parts: weighted residual rather than false unweighted
    # theorem transfer. Conservative floating point operation error budget
    # (normal-domain float32; subnormal roundoff allowance is included).
    tv=torch.zeros_like(A[0])
    for a,b in zip(A,A[1:]):tv.add_((b-a).abs())
    unit=2.**-24;steps=len(A)+12;gamma=steps*unit/(1-steps*unit)
    bound=.5*scale*(A[-1].abs()+tv)+gamma*magnitude+torch.finfo(torch.float32).tiny*steps
    bound*=base.gt(0.)
    dense*=base.gt(0.);quant*=base.gt(0.)
    err=(dense.double()-quant.double()).abs()
    if bool((err>bound+1e-12).any()):raise RuntimeError("Actual frozen weighted Mesh raw error exceeded bound")
    return dense,quant,bound,tv

def certify_rows(base,quant,bound,cap):
    if (base.shape!=quant.shape or base.shape!=bound.shape or not math.isfinite(cap) or not 1e-6<=cap<=.1
        or not bool(torch.isfinite(base).all() and torch.isfinite(quant).all() and torch.isfinite(bound).all())
        or bool((bound<0).any())):raise ValueError("Bounded native Mesh row certificate")
    active=base>0.;u=2.**-24
    qpre=(base+quant).double()
    # Include float32 addition error in both rounded proposals.
    B=bound+u*(2*base.double().abs()+2*quant.double().abs()+bound)+torch.finfo(torch.float32).tiny
    B*=active
    hi=qpre+B;lo=qpre-B
    q_veto=((qpre<=0)&active).any(dim=-1,keepdim=True)
    certain_veto=((hi<=0)&active).any(dim=-1,keepdim=True)
    certain_open=((lo>0)|~active).all(dim=-1,keepdim=True)
    stable=torch.where(q_veto,certain_veto,certain_open)
    empty=~active.any(dim=-1,keepdim=True)
    p=qpre.clamp(0.,1.);mass=p.sum(dim=-1,keepdim=True);l1=B.sum(dim=-1,keepdim=True)
    # A row's sum and division are rounded. Bound both via a conservative
    # gamma for the row width and normalization operations.
    gamma=(base.shape[-1]+8)*u/(1-(base.shape[-1]+8)*u)
    lower=mass-l1-gamma*(mass+l1)
    estimate=2*l1/lower.clamp_min(1e-30)+8*gamma
    estimate=torch.where(q_veto|empty,torch.zeros_like(estimate),estimate)
    safe=stable & (((lower>1e-8)&(estimate<=cap))|q_veto|empty)
    return dict(admitted=bool(safe.all()),stable_rows=int(stable.sum()),total_rows=stable.numel(),
        certified_rows=int(safe.sum()),max_row_l1_bound=float(estimate[torch.isfinite(estimate)].max()) if bool(torch.isfinite(estimate).any()) else 1e30,
        branch_uncertain=int((~stable).sum())),estimate,safe,stable

def _apply(base,delta):
    p=(base+delta).clamp(0.,1.)
    veto=((base>0)&(p<=0)).any(dim=-1,keepdim=True);p=torch.where(veto,base,p)
    mass=p.sum(dim=-1,keepdim=True)
    return torch.where(mass>1e-8,p/mass.clamp_min(1e-8),p),veto

@contextmanager
def weighted_mesh_trial(core,*,policy,cap,disposable=False):
    from .cam_mesh_ternary import _SCOPE as ternary
    t=ternary.get()
    if (policy not in ("observe","guard") or not 1e-6<=cap<=.1 or disposable is not True
        or _SCOPE.get() is not None or t is None or t["core"] is not core or t["mode"]!="feedback"):
        raise ValueError("Explicit nested actual ternary feedback certificate")
    rows=[];token=_SCOPE.set(dict(core=core,loop=core.spiking_language_loop,ternary=t,policy=policy,cap=cap,rows=rows))
    try:
        yield rows
        if len(rows)!=len(t["rows"]):raise RuntimeError("Incomplete actual weighted native certificate")
    finally:_SCOPE.reset(token)

def weighted_transport_if_scoped(loop,credit,q,wire,frames,indices,zonal,recurrent,samples,mod):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return q
    from .cam_residual_certificate import residual_transport_if_scoped
    residual_selection=residual_transport_if_scoped(loop,credit,q,wire,frames,indices,zonal,recurrent,samples,mod)
    if residual_selection is not None:return residual_selection
    c=s["core"];m=c.moe_cortex.synaptic_mesh
    if not c.life.training_active or len(credit)!=len(samples) or len(credit)!=len(indices):raise RuntimeError("Actual weighted eligibility required")
    rows=[];admitted=True
    for name,base,targets,elig,rec in (("zonal",m.zone_connection_weights,m.zone_targets,zonal,False),
                                     ("recurrent",m.recurrent_connection_weights,m.recurrent_targets,recurrent,True)):
        dense,quant,B,tv=_linear_bound(base,targets,credit,q,elig,samples,m.learning_rate,mod,loop.temporal_bins,wire.scale,rec)
        cert,estimate,safe,stable=certify_rows(base,quant,B,s["cap"])
        actual_d,dv=_apply(base,dense);actual_q,qv=_apply(base,quant);drift=(actual_d.double()-actual_q.double()).abs().sum(dim=-1,keepdim=True)
        if bool(((dv!=qv)&stable).any()) or bool(((drift>estimate+1e-6)&safe).any()):
            raise RuntimeError("Actual normalized frozen Mesh certificate violated")
        rows.append(dict(name=name,**cert,actual_max_row_l1=float(drift.max()),actual_branch_changes=int((dv!=qv).sum()),
            raw_error_max=float((dense.double()-quant.double()).abs().max()),raw_bound_max=float(B.max()),coefficient_variation_max=float(tv.max()),
            actual_frobenius=float((actual_d-actual_q).norm()),
            source=dict(base=_audit_tensor(base),targets=_audit_tensor(targets),eligibility=_audit_tensor(torch.stack(elig)))))
        admitted=admitted and cert["admitted"]
    use_quant=s["policy"]=="observe" or admitted
    # Native compression still uses local encode/decode; if the certificate
    # fails the actual dense credit is passed, preserving native behavior.
    receipt=dict(policy=s["policy"],cap=s["cap"],ticks=[frames[i].tick_id for i in indices],admitted=admitted,used_quant=use_quant,
        dense_bytes=credit.numel()*4,encoded_bytes=len(wire.data)+4,
        learning_rate=float(m.learning_rate),task_modulation=float(mod),denominator=int(loop.temporal_bins),
        chemical_samples=[dict(da_phasic=float(q.da_phasic),nmda_gain=float(q.nmda_gain)) for q in samples],
        actual_transport_bytes=(len(wire.data)+4 if use_quant else credit.numel()*4),
        accounted_tick_shape_metadata_bytes=8*len(indices)+8,channels=rows)
    s["rows"].append(receipt)
    return q if use_quant else credit
