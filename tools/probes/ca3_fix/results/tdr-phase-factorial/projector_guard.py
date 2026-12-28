"""Experimental readout-write projection using observed prior A train features.

This is an isolated source probe, not production learning policy or a fitted decoder.
"""
import torch
def build_basis(rows):
 if not rows: raise ValueError("no eventful prior native update features")
 X=torch.stack([r.detach().to(device="cpu",dtype=torch.float64) for r in rows])
 if X.ndim!=2 or not torch.isfinite(X).all():raise ValueError("invalid native features")
 _,s,vh=torch.linalg.svd(X,full_matrices=False)
 if not len(s) or s[0]<=0:raise ValueError("degenerate prior features")
 keep=s>s[0]*1e-8
 return vh[keep].T.contiguous(),s
def residual(x,basis):
 Q=basis.to(device=x.device,dtype=torch.float64)
 d=x.detach().to(torch.float64)
 return (d-Q@(Q.T@d)).to(x)
def audit_scores(W,basis):
 """All registered token columns, no answer masks; chunked detached scores."""
 q=basis.to(device=W.device)
 return torch.cat([q.T@W[:,i:i+512].detach().to(q) for i in range(0,W.shape[1],512)],dim=1).cpu()
