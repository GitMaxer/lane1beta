"""Research-only low-sample dual Gram solver for exact streamed count replay."""
from __future__ import annotations
import torch

def fit_count_dual(archive,old_y,new_x,new_y,chunk,regularization=.1):
    if (type(chunk) is not int or chunk<1 or regularization<=0 or old_y.ndim!=2 or len(old_y)!=archive.shape[0] or new_x.ndim!=2 or new_x.shape[1]!=archive.shape[1] or new_y.shape!=(len(new_x),old_y.shape[1]) or any(not torch.isfinite(v).all() for v in (old_y,new_x,new_y))):
        raise ValueError("invalid streamed dual replay")
    n0=len(old_y);n=n0+len(new_x);d=archive.shape[1]+1
    if n>d:raise ValueError("dual requires sample count no larger than design width")
    # Keep old and new ranges separate to make exact selective decode explicit.
    ranges=[(i,min(i+chunk,n0),True) for i in range(0,n0,chunk)]+[(i,min(i+chunk,n),False) for i in range(n0,n,chunk)]
    k=torch.zeros(n,n,dtype=torch.float64);read=0;peak=0;decodes=0
    def load(r):
        nonlocal read,decodes
        start,end,old=r
        if old:
            x,b=archive.restore_slice(start,end,archive.source_sha256,archive.archive_sha256);read+=b;decodes+=1
        else:x=new_x[start-n0:end-n0]
        return torch.cat((x,torch.ones(len(x),1)),dim=1).double()
    for i,r in enumerate(ranges):
        x=load(r);a,b,_=r
        for j,s in enumerate(ranges[:i+1]):
            c,e,_=s;y=x if j==i else load(s);v=x@y.T
            k[a:b,c:e]=v
            if j!=i:k[c:e,a:b]=v.T
            peak=max(peak,(x.numel()+(0 if j==i else y.numel()))*8)
    alpha=torch.linalg.solve(k+regularization*torch.eye(n,dtype=torch.float64),torch.cat((old_y,new_y)).double())
    w=torch.zeros(d,alpha.shape[1],dtype=torch.float64)
    for r in ranges:
        a,b,_=r;x=load(r);w+=x.T@alpha[a:b]
    return w.float(),dict(chunks=len(ranges),old_slice_decodes=decodes,decoded_payload_bytes=read,peak_design_pair_bytes=peak,dual_gram_rhs_bytes=(k.numel()+alpha.numel())*8)
