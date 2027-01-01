"""Sign-aware archived block intervals; deterministic query-time exact column fetch."""
import torch
def build(R,width):
    if R.dtype!=torch.float64 or R.ndim!=2 or width<=0 or not torch.isfinite(R).all():raise ValueError('finite matrix')
    mins=[];maxs=[]
    for a in range(0,R.shape[1],width):
        z=R[:,a:a+width];mins.append(z.amin(dim=1));maxs.append(z.amax(dim=1))
    return dict(width=width,min=torch.stack(mins,dim=1),max=torch.stack(maxs,dim=1),vocab=R.shape[1],max_abs=float(R.abs().max()),rows=R.shape[0])
def search(base,c,env,fetch,budget=4096,batch=32,check_dense=None):
    if base.dtype!=torch.float64 or c.dtype!=torch.float64 or len(base)!=env['vocab'] or len(c)!=env['rows'] or not torch.isfinite(base).all() or not torch.isfinite(c).all():raise ValueError('finite shape')
    lo0=c[:,None]*env['min'];hi0=c[:,None]*env['max']
    lo=torch.minimum(lo0,hi0).sum(0).repeat_interleave(env['width'])[:len(base)]
    hi=torch.maximum(lo0,hi0).sum(0).repeat_interleave(env['width'])[:len(base)]
    eps=64*torch.finfo(torch.float64).eps*(float(base.abs().max())+float(c.abs().sum())*env['max_abs']+1.)
    lo=lo+base-eps;hi=hi+base+eps
    if check_dense is not None and not bool(((check_dense>=lo)&(check_dense<=hi)).all()):raise RuntimeError('invalid block enclosure')
    seen=torch.zeros(len(base),dtype=torch.bool);val=torch.full_like(base,-torch.inf);steps=[];n=0
    while n<min(budget,len(base)):
        possible=hi.clone();possible[seen]=-torch.inf
        take=min(batch,budget-n,int((~seen).sum()))
        if take==0:break
        ix=torch.argsort(possible,descending=True,stable=True)[:take]
        z=fetch(ix);r=base[ix]+c@z
        if not bool(torch.isfinite(r).all()):raise RuntimeError('nonfinite exact fetch')
        seen[ix]=True;val[ix]=r;lo[ix]=r-eps;hi[ix]=r+eps;n+=len(ix)
        w=int(val.argmax());rivals=hi.clone();rivals[w]=-torch.inf;gap=float(lo[w]-rivals.max())
        steps.append(dict(fetched=n,winner=w,gap=gap,certified=gap>0))
        if gap>0:
            if check_dense is not None and w!=int(check_dense.argmax()):raise RuntimeError('false certified winner')
            return dict(certified=True,winner=w,fetched=n,gap=gap,steps=steps)
    return dict(certified=False,winner=None,fetched=n,steps=steps)
