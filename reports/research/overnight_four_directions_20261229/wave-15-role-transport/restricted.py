"""Full-vocabulary centered objective restricted to actually supervised columns."""
import torch
def restricted_fit(features,targets,ids,vocab_size,ridge=.1):
    if type(vocab_size) is not int or vocab_size<len(ids) or not ids or len(set(ids))!=len(ids) or ridge<=0:raise ValueError('geometry')
    x=features.detach().double();y=targets.detach().long()
    if x.ndim!=2 or len(y)!=len(x) or not torch.isfinite(x).all() or not len(x):raise ValueError('rows')
    cross=torch.stack([x[y==t].sum(0) for t in ids],dim=1)
    if any(not bool((y==t).any()) for t in ids) or not bool(torch.isin(y,torch.tensor(ids,dtype=y.dtype,device=y.device)).all()):raise ValueError('unsupported label')
    g=x.T@x;g.diagonal().add_(ridge);factor=torch.linalg.cholesky(g)
    full=torch.cholesky_solve(cross-cross.sum(1,keepdim=True)/vocab_size,factor)
    subset=torch.cholesky_solve(cross-cross.mean(1,keepdim=True),factor)
    return full.float(),subset.float()
