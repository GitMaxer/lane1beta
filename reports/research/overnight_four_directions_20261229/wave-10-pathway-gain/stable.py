"""Constrained source-blind familiar-state novelty estimators."""
import torch
def ca3feat(z):
 x=2*torch.tensor(z,dtype=torch.float64).flatten()-1
 return torch.cat((x/x.norm().clamp_min(1e-12),torch.ones(1,dtype=x.dtype)))
def fit(rows):
 x=torch.stack([ca3feat(r['ca3']) for r in rows]);y=torch.stack([torch.tensor(r['ec'],dtype=torch.float64).flatten() for r in rows])
 w=x.T@torch.linalg.solve(x@x.T+.1*torch.eye(len(x),dtype=x.dtype),y)
 mu=y.mean(0);u,s,vh=torch.linalg.svd(y-mu,full_matrices=False)
 basis=vh[:min(8,int((s>1e-10).sum()))]
 return w,mu,basis
def scores(model,row):
 w,mu,basis=model;y=torch.tensor(row['ec'],dtype=torch.float64).flatten()
 p=(ca3feat(row['ca3'])@w).clamp(-1.,1.)
 x=y-mu;recon=(x@basis.T)@basis
 return dict(ca3=float((p-y).square().mean()),ec_subspace=float((x-recon).square().mean()))
