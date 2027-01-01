"""Label-free dual score correction, fixed train-only gate, no target IDs."""
import torch
def center(x):return x-x.mean(dim=-1,keepdim=True)
def fit(cur,delta,method):
    # cur [n,d], delta [n,v], float64; no semantic target or held rows.
    u,s,vh=torch.linalg.svd(cur,full_matrices=False)
    threshold=s.max()*1e-4;keep=s>threshold
    if not bool(keep.any()):raise ValueError('degenerate calibration')
    if method=='pinv':g=torch.where(keep,1/s.clamp_min(1e-30),torch.zeros_like(s))
    elif method=='ridge':
        lam=.01*s.square().mean();g=s/(s.square()+lam)
    else:raise ValueError('unknown method')
    left=vh.T*g
    right=u.T@delta
    return left,right,int(keep.sum())
def coefficients(x,lr):return (x@lr[0])
def apply(x,lr,cal,guard=False):
    a=coefficients(x,lr);near=float(torch.nn.functional.cosine_similarity(x[None,:],cal,dim=1).max())
    # coefficient mass must be in anchor coordinates: rotate back into original TRAIN rows.
    # supplied factor uses right = U^T @ delta; gate L1 on actual anchors stored separately.
    u=lr[3];c=a@u.T
    l1=float(c.abs().sum());ok=l1<=2 and near>=.90
    z=a@lr[1]
    return (z if ok or not guard else torch.zeros_like(z)),dict(l1=l1,nearest_cos=near,allowed=ok)
def fit_bound(cur,delta,method):
    l,r,k=fit(cur,delta,method);u,_,_=torch.linalg.svd(cur,full_matrices=False);return l,r,k,u
