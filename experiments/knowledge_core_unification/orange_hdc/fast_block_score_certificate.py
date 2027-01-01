"""Equivalent strict certificate using deterministic threshold top-k candidate selection."""
import torch
def top_candidates(possible,n):
    if n<=0:raise ValueError('empty selection')
    threshold=torch.topk(possible,n,sorted=False).values.min()
    strict=torch.where(possible>threshold)[0]
    ties=torch.where(possible==threshold)[0][:n-len(strict)]
    out=torch.cat((strict,ties));return torch.sort(out).values
def search_fast(base,c,env,fetch,budget=4096,batch=32,check_dense=None):
    if base.dtype!=torch.float64 or c.dtype!=torch.float64 or len(base)!=env['vocab'] or len(c)!=env['rows'] or not torch.isfinite(base).all() or not torch.isfinite(c).all():raise ValueError('finite shape')
    lo0=c[:,None]*env['min'];hi0=c[:,None]*env['max']
    lo=torch.minimum(lo0,hi0).sum(0).repeat_interleave(env['width'])[:len(base)]
    hi=torch.maximum(lo0,hi0).sum(0).repeat_interleave(env['width'])[:len(base)]
    eps=64*torch.finfo(torch.float64).eps*(float(base.abs().max())+float(c.abs().sum())*env['max_abs']+1.)
    lo=lo+base-eps;hi=hi+base+eps
    if check_dense is not None and not bool(((check_dense>=lo)&(check_dense<=hi)).all()):raise RuntimeError('invalid enclosure')
    seen=torch.zeros(len(base),dtype=torch.bool);val=torch.full_like(base,-torch.inf);n=0
    while n<min(budget,len(base)):
        possible=hi.masked_fill(seen,-torch.inf);take=min(batch,budget-n,len(base)-n)
        if take==0:break
        ix=top_candidates(possible,take);z=fetch(ix);r=base[ix]+c@z
        if not bool(torch.isfinite(r).all()):raise RuntimeError('nonfinite fetch')
        seen[ix]=True;val[ix]=r;lo[ix]=r-eps;hi[ix]=r+eps;n+=len(ix)
        w=int(val.argmax());rivals=hi.clone();rivals[w]=-torch.inf;gap=float(lo[w]-rivals.max())
        if gap>0:
            if check_dense is not None and w!=int(check_dense.argmax()):raise RuntimeError('false certificate')
            return dict(certified=True,winner=w,fetched=n,gap=gap)
    return dict(certified=False,winner=None,fetched=n)
