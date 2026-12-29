"""Small causal training-only span credit, actual previously scored read directions."""
import torch,math
def span_direction(current,prior,alpha=1.,restore_current=True,cap=2.5,eps=1e-8,trust=False):
    if current.ndim!=1 or not torch.is_floating_point(current) or not torch.isfinite(current).all():raise ValueError('current geometry')
    if not 0<=alpha<=1 or not 1<=cap<=4 or eps<=0:raise ValueError('controls')
    x=current.double();xn=float(x@x)
    selected=[]
    for p in prior:
        if p.shape!=current.shape or not torch.isfinite(p).all():raise ValueError('prior geometry')
        q=p.double();pn=float(q@q)
        if pn>1e-12 and float(x@q)>0:selected.append(q)
    if not selected or xn<=1e-12:return current.clone(),dict(applied=False,rank=0,selected=0,scale=1.,self_ratio=1.)
    # Row-span, FP64 orthogonal basis. Rank threshold relative to observed scale.
    _,sv,vt=torch.linalg.svd(torch.stack(selected),full_matrices=False)
    mask=sv>max(eps,float(sv[0])*eps);basis=vt[mask]
    if not len(basis):return current.clone(),dict(applied=False,rank=0,selected=len(selected),scale=1.,self_ratio=1.)
    proj=(x@basis.T)@basis
    fraction=float(proj@proj)/xn
    if trust and fraction>eps:alpha=min(alpha,(1-1/cap)/fraction)
    u=x-alpha*proj;raw_dot=float(u@x);scale=1.
    if restore_current and raw_dot>max(eps*xn,1e-12):scale=min(cap,xn/raw_dot);u=u*scale
    # If projection removes virtually everything, leave residual tiny (no amplified noise).
    out=u.to(current);dot=float(out.double()@x)
    return out,dict(applied=True,rank=int(mask.sum()),selected=len(selected),scale=scale,self_ratio=dot/xn,alpha=alpha,span_fraction=fraction,
                    residual_ratio=float(out.double().norm())/math.sqrt(xn),max_prior_dot_before=max(abs(float(x@p)) for p in selected),
                    max_prior_dot_after=max(abs(float(out.double()@p)) for p in selected))
