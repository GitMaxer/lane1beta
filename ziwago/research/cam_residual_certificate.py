"""Experimental native signed residual certificate without dense shadow in gate.

The existing ternary trial still independently audits actual/native W. This
function computes only the quantized FP32 proposal required by the gate.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

_SCOPE=ContextVar("cam_residual_certificate",default=None)

@contextmanager
def residual_certificate_trial(core,*,disposable=False):
    from .cam_mesh_weighted_certificate import _SCOPE as outer
    s=outer.get()
    if (disposable is not True or _SCOPE.get() is not None or s is None or s["core"] is not core
        or s["policy"]!="guard" or s["rows"]):
        raise ValueError("Explicit nested native signed residual guard")
    token=_SCOPE.set(s)
    try:yield s["rows"]
    finally:_SCOPE.reset(token)

def signed_bound(base,targets,credit,q,elig,samples,lr,mod,denom,scale,recurrent):
    # R_t = sum_{u<=t}(x_u - q_u). The actual local weight discrepancy
    # telescopes to a_T R_T + sum_t (a_t - a_{t+1}) R_t.
    R=(credit.double()-q.double()).cumsum(0)
    if float(R.abs().max())>scale*.5+1e-12:raise ValueError("Cumulative actual bounded feedback residual")
    quant=torch.zeros_like(base);mag=torch.zeros_like(base,dtype=torch.float64)
    signed=torch.zeros_like(mag);triangle=torch.zeros_like(mag);tv=torch.zeros_like(mag)
    prev=None
    for t,(e,chem) in enumerate(zip(elig,samples,strict=True)):
        da=max(.25,min(2.,.5+chem.da_phasic));gain=chem.nmda_gain if recurrent else 1.
        coef=lr*mod*da*gain
        a=e.double()*(coef/denom)
        quant.add_(coef*e*q[t][targets],alpha=1./denom)
        mag.add_(a.abs()*(credit[t][targets].double().abs()+q[t][targets].double().abs()))
        if prev is not None:
            diff=prev-a;term=diff*R[t-1][targets]
            signed.add_(term);triangle.add_(term.abs());tv.add_(diff.abs())
        prev=a
    last=prev*R[-1][targets];signed.add_(last);triangle.add_(last.abs())
    steps=len(elig)+12;u=2.**-24;gamma=steps*u/(1-steps*u)
    # Include roundoff in both actual native FP32 proposals plus a generous
    # FP64 bound on the certificate's own residual/products/summation.
    dsteps=8*len(elig)+24;du=2.**-53;dgamma=dsteps*du/(1-dsteps*du)
    fp=gamma*mag+torch.finfo(torch.float32).tiny*steps
    fp64=dgamma*(triangle+mag)+torch.finfo(torch.float64).tiny*dsteps
    worst=.5*scale*(prev.abs()+tv)+fp
    tight=signed.abs()+fp+fp64
    bound=torch.minimum(worst,tight)
    active=base.gt(0.);quant*=active;bound*=active;worst*=active
    return quant,bound,worst,triangle*active

def residual_transport_if_scoped(loop,credit,q,wire,frames,indices,zonal,recurrent,samples,mod):
    s=_SCOPE.get()
    if s is None or s["loop"] is not loop:return None
    from .cam_mesh_weighted_certificate import _audit_tensor,certify_rows
    c=s["core"];m=c.moe_cortex.synaptic_mesh
    if not c.life.training_active or len(credit)!=len(samples) or len(credit)!=len(indices):raise RuntimeError("Actual weighted residual source")
    rows=[];admitted=True;worst_admitted=True
    for name,base,targets,elig,rec in (("zonal",m.zone_connection_weights,m.zone_targets,zonal,False),
                                     ("recurrent",m.recurrent_connection_weights,m.recurrent_targets,recurrent,True)):
        quant,B,old,triangle=signed_bound(base,targets,credit,q,elig,samples,m.learning_rate,mod,loop.temporal_bins,wire.scale,rec)
        cert,_,safe,stable=certify_rows(base,quant,B,s["cap"])
        prior,*_=certify_rows(base,quant,old,s["cap"])
        if prior["admitted"] and not cert["admitted"]:raise RuntimeError("Tighter native certificate lost prior admission")
        admitted=admitted and cert["admitted"];worst_admitted=worst_admitted and prior["admitted"]
        rows.append(dict(name=name,**cert,worst_admitted=prior["admitted"],worst_certified_rows=prior["certified_rows"],
            signed_raw_bound_max=float(B.max()),worst_raw_bound_max=float(old.max()),triangle_max=float(triangle.max()),
            source=dict(base=_audit_tensor(base),targets=_audit_tensor(targets),eligibility=_audit_tensor(torch.stack(elig)))))
    receipt=dict(policy="residual_guard",cap=s["cap"],ticks=[frames[i].tick_id for i in indices],admitted=admitted,worst_admitted=worst_admitted,used_quant=admitted,
        dense_bytes=credit.numel()*4,encoded_bytes=len(wire.data)+4,learning_rate=float(m.learning_rate),task_modulation=float(mod),
        denominator=int(loop.temporal_bins),chemical_samples=[dict(da_phasic=float(t.da_phasic),nmda_gain=float(t.nmda_gain)) for t in samples],
        actual_transport_bytes=(len(wire.data)+4 if admitted else credit.numel()*4),accounted_tick_shape_metadata_bytes=8*len(indices)+8,channels=rows)
    s["rows"].append(receipt)
    return q if admitted else credit
