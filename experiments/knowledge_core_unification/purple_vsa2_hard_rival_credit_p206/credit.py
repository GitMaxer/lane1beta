"""Experimental local synaptic error concentration, preserves L2 credit norm."""
import torch
@torch.no_grad()
def concentrate(error,k):
    if error.ndim!=1 or len(error)<=k or k not in (0,1,8) or not bool(torch.isfinite(error).all()):raise ValueError('full native error')
    if k==0 or not bool(error.norm()>1e-12):return error,None
    target=int(error.argmax());p=1-error[target];neg=-error.clone();neg[target]=-torch.inf;vals,cols=torch.topk(neg,k);rival=int(cols[0]);margin=float(torch.log(p.clamp_min(1e-30))-torch.log(vals[0].clamp_min(1e-30)))
    if bool(error[target]<=0) or not bool(vals[0]>0) or margin>=.25:return error,dict(target=target,rival=rival,margin=margin,changed=False)
    focus=torch.zeros_like(error);focus[target]=1.;focus[cols]=-vals/vals.sum();mix=.5*error+.5*focus;mix[target]=0.;mix[target]=-mix.double().sum().to(mix);mix*=error.norm()/mix.norm().clamp_min(1e-30)
    assert torch.isclose(mix.norm(),error.norm(),atol=1e-6,rtol=1e-6)
    return mix,dict(target=target,rival=rival,margin=margin,changed=True)
