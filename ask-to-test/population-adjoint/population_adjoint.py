"""Independent FP64 forward oracle and disposable local cotangent correction.
No native source file edits. Derivative freezes discrete source indices,
historical input/previous history, and actual event admission, not BPTT.
"""
import torch
import torch.nn.functional as F


def pool(x,n):
    # Independent integer interval construction, including overlapping bins.
    t=x.size(0)
    return torch.stack([x[(i*t)//n:((i+1)*t+n-1)//n].mean(0) for i in range(n)])


def norm(x,eps=1e-12):
    return x / x.norm().clamp_min(eps)


def post_population_vjp(raw, cotangent, threshold=1e-6):
    """Forward is identity for norm <= 1e-6, unit direction otherwise.
    At boundary the two branches do not agree; no cross-branch derivative claim.
    """
    length=raw.norm()
    if bool(length > threshold):
        u=raw/length
        return (cotangent-u*(u@cotangent))/length
    return cotangent.clone()


def raw_population(loop,onset):
    if onset and loop.architecture_id==loop.ROLE_PRODUCT:
        from ziwago.cognition.language.role_product import role_product
        return role_product(loop.last_features[:64],loop.role_basis)
    return loop.last_mesh_vector_bins.mean(0) @ loop.temporal_encoder


def adjusted_credit(loop,onset,credit):
    if loop.architecture_id not in (loop.ARCHITECTURE,loop.ROLE_PRODUCT):
        raise ValueError('Independent corrected law supports ordinary and role-product only')
    c=credit.clone();v=raw_population(loop,onset)
    c[384:512]=post_population_vjp(v,c[384:512]);return c


def oracle_forward(a,E,T,src,ff,previous,onset,n,rate_scale,role_basis=None):
    """Direct full FP64 forward, not based on received native bins/gradients."""
    z=ff.shape[1];live=(src>=0).any(1);indices=src.clamp_min(0)
    mass=torch.zeros((len(a),z),dtype=a.dtype,device=a.device).scatter_add(1,indices,a*(src>=0))
    raw_u=pool(ff*mass[:,:,None],n).sum((0,1));u=norm(raw_u)
    prior=torch.zeros_like(u) if onset or not bool(u.detach().any()) else previous
    history=norm(u+prior.roll(1))
    basis=E.reshape(-1,128,E.size(1)).sum(0)
    binding_raw=(torch.cat((u,prior))@basis).square();binding=norm(binding_raw)
    pop=torch.where(live[:,None],a,0.)
    v=pool(pop@E,n).mean(0)@T
    if role_basis is not None and onset:
        centered=u-role_basis['center'].to(u);axis=role_basis['axis'].to(u);projection=centered@axis
        content=centered-projection*axis;raw_role=torch.cat((content,projection/role_basis['scale'].to(u)*content))
        v=norm(raw_role) if bool(u.detach().any()) else raw_role*0
    vnorm=v.norm();p=v/vnorm if bool(vnorm.detach()>1e-6) else v
    rates=pool(pop,n).abs().mean(1)*rate_scale
    feat=torch.cat((u,history,binding,p,rates));feat=torch.where(live.any(),feat,feat*0.)
    return feat,{'u_norm':raw_u.norm(),'history_norm':(u+prior.roll(1)).norm(),'binding_norm':binding_raw.norm(),'population_norm':vnorm,'live_ticks':int(live.sum())}


def oracle(loop,frames,previous,onset,credit):
    with torch.enable_grad():
        a=torch.cat([f.mesh_activity for f in frames]).detach().double().requires_grad_()
        E=loop.mesh_vector_encoder.detach().double().requires_grad_();T=loop.temporal_encoder.detach().double().requires_grad_()
        src=torch.cat([f.mesh_final_source for f in frames]).detach().long();ff=torch.stack([f.zone_afferents[:,0,:] for f in frames]).detach().double()
        role=loop.role_basis if loop.architecture_id==loop.ROLE_PRODUCT else None
        f,meta=oracle_forward(a,E,T,src,ff,previous.detach().double(),onset,loop.temporal_bins,loop.rate_feature_scale,role)
        q=(f*credit.detach().double()).sum();grads=torch.autograd.grad(q,(a,E,T),allow_unused=True)
        gs=tuple(torch.zeros_like(x) if g is None else g.detach() for x,g in zip((a,E,T),grads))
        return f.detach(),gs,{k:float(v) if not isinstance(v,int) else v for k,v in meta.items()}


def assembled(loop,frames,parts):
    """Reconstruct native FP32 unscaled pre-learning update transpose; update gain/1/n separate."""
    latent,rate,direct,binding=parts;E=loop.mesh_vector_encoder;T=loop.temporal_encoder;t=len(frames)
    dv=loop._temporal_bin_credit_to_ticks(latent@T.T,t)
    rates=loop._temporal_bin_credit_to_ticks(rate[:,None]*loop.last_mesh_population_bins.sign()*loop.rate_feature_scale/E.size(0),t)
    a=direct+dv@E.T+rates
    live=torch.tensor([bool((f.mesh_final_source>=0).any()) for f in frames],device=a.device);a=a*live[:,None]
    return a, binding+loop.last_mesh_population_ticks.T@dv,loop.last_mesh_vector_bins.T@latent


def compare(actual,expected,seed):
    g=torch.Generator(device='cpu').manual_seed(seed);out={}
    for key,x,y in zip(('activity','encoder','temporal'),actual,expected):
        x=x.detach().cpu().double();y=y.detach().cpu().double();delta=x-y
        d=torch.randn(y.shape,generator=g,dtype=torch.float64);d=d/d.norm()
        out[key]={'max_abs':float(delta.abs().max()),'l2':float(delta.norm()),'oracle_l2':float(y.norm()),'directional_abs':float((delta*d).sum().abs()),'coordinate_count':y.numel()}
    return out


def guarded_predict(original, loop, out, token_ids, mode=None):
    """Disposable corrected path; refuse unsupported online role before receipt.
    Match the native issue-credit decision; inference is not disabled.
    """
    from ziwago.cortex.spiking_language import _NO_PREDICTION_CREDIT
    full=bool(loop.token_ids) and (token_ids is loop.token_ids or
        (isinstance(token_ids,(list,tuple)) and list(token_ids)==loop.token_ids))
    issue=full and loop.learning_enabled and (mode or loop.mode)=='normal' and not torch.is_inference_mode_enabled() and not any(owner is loop for owner in _NO_PREDICTION_CREDIT.get())
    if issue:
        if loop.architecture_id not in (loop.ARCHITECTURE,loop.ROLE_PRODUCT) or loop._active_role_aligned_trace is not None:
            raise ValueError('Corrected population adjoint refuses unsupported aligned-role online credit before prediction receipt')
        loop.validate_online_learning()
    return original(loop,out,token_ids,mode)
