"""Bounded local matrix direction protection for the native mesh-vector encoder."""
import torch,math

def basis(rows,eps=1e-8):
 if not torch.is_tensor(rows) or rows.ndim!=2 or not torch.is_floating_point(rows) or not torch.isfinite(rows).all() or eps<=0:raise ValueError('invalid anchor rows')
 x=rows.detach().double();norm=x.norm(dim=1);x=x[norm>eps]
 if not len(x):raise ValueError('empty actual population observations')
 x=x/x.norm(dim=1,keepdim=True);_,sv,vt=torch.linalg.svd(x,full_matrices=False);mask=sv>max(eps,float(sv[0])*eps);B=vt[mask].contiguous();assert len(B)>0 and torch.allclose(B@B.T,torch.eye(len(B),dtype=torch.float64,device=B.device),atol=1e-7,rtol=0.)
 return B,sv[mask]

def direction(U,B,mode,ach=None,cap=1.):
 if not torch.is_tensor(U) or U.ndim!=2 or not torch.is_floating_point(U) or not torch.isfinite(U).all() or B.ndim!=2 or B.shape[1]!=U.shape[0] or not torch.isfinite(B).all():raise ValueError('invalid local matrix')
 if not isinstance(cap,(int,float)) or not math.isfinite(float(cap)) or not 0<=cap<=1:raise ValueError('invalid native fraction cap')
 alpha=1.
 if mode=='adaptive':
  if not isinstance(ach,(int,float)) or not math.isfinite(float(ach)) or not 0<=ach<=1:raise ValueError('measured ACh required')
  alpha=.5+.5*float(ach)
 elif mode not in ('projection','norm_control'):raise ValueError(mode)
 x=U.detach().double();b=B.to(x);component=b.T@(b@x);y=x-alpha*component;xn=float(x.norm());yn=float(y.norm());ratio=min(float(cap),1.,yn/max(1e-12,xn)) if xn>0 else 0.
 if mode=='norm_control':y=x*ratio
 elif yn>1e-12:y=y*min(1.,ratio*xn/yn)
 out=y.to(U);meta=dict(mode=mode,alpha=alpha,ach=None if ach is None else float(ach),rank=int(B.shape[0]),cap=float(cap),raw_norm=xn,direction_norm=float(out.double().norm()),removed_norm=float((x-out.double()).norm()),same_norm_ratio=ratio,raw_anchor_overlap=float((b@x).norm()),protected_anchor_overlap=float((b@out.double()).norm()))
 return out,meta
