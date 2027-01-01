"""Conservative detached FP64 certificate for omitted full-score residuals."""
import torch
def build(R,K):
    if R.ndim!=2 or K<0 or K>R.shape[1] or not bool(torch.isfinite(R).all()):raise ValueError('invalid finite residual or K')
    magnitude=R.abs().amax(dim=0)
    order=torch.argsort(magnitude,descending=True,stable=True)
    ids=order[:K];tail=float(magnitude[order[K]]) if K<R.shape[1] else 0.
    return dict(ids=ids,values=R[:,ids].contiguous(),tail=tail,max_abs=float(magnitude.max()),vocab=R.shape[1])
def certified_score(base,c,model):
    if base.dtype!=torch.float64 or c.dtype!=torch.float64 or not bool(torch.isfinite(base).all() and torch.isfinite(c).all()): raise ValueError('finite FP64 required')
    idx=model['ids'];require_shape=(base.ndim==1 and len(base)==model['vocab'] and c.numel()==model['values'].shape[0])
    if not require_shape:raise ValueError('shape')
    out=base.clone();out[idx]+=c@model['values']
    if not bool(torch.isfinite(out).all()):raise ValueError('nonfinite corrected score')
    l1=float(c.abs().sum()); eps=32*torch.finfo(torch.float64).eps*(float(base.abs().max())+l1*model['max_abs']+1.)
    tail=l1*model['tail']+eps
    err=torch.full_like(base,tail);err[idx]=eps
    winner=int(out.argmax());lo=out[winner]-err[winner];hi=out+err;hi[winner]=-torch.inf
    return out,dict(winner=winner,certified=bool(lo>hi.max()),cert_margin=float(lo-hi.max()),tail_bound=tail,rounding_bound=eps,l1=l1)
