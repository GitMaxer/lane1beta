"""Actual decoder-coordinate single target margin with exact old FIT protection.
No answer at inference; FIT teacher supplied only by stock training protocol.
Remaining full vocabulary participates in margin; native physical read required.
"""
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y450.protect import basis,errors
MARGIN=.02
OLD_TOL=2e-6

def norm_delta(a,b,block=1024):
 return sum(float(((a[:,i:i+block].double()-b[:,i:i+block].double())**2).sum()) for i in range(0,a.shape[1],block))**.5

def scaled(a,b,factor,block=1024):
 out=torch.empty_like(a)
 for i in range(0,a.shape[1],block):
  x=a[:,i:i+block].double();out[:,i:i+block]=(x+factor*(b[:,i:i+block].double()-x)).float()
 return out

def measure(x,w,target):
 s=torch.as_tensor(x,dtype=torch.float32)@w;other=s.clone();other[target]=-torch.inf
 return float(s[target]-other.max()),int(s.argmax()),int(other.argmax())

def target_step(w,x,protected,target,base,cap,*,margin=MARGIN):
 if w.dtype!=torch.float32 or w.ndim!=2 or w.shape!=base.shape or w.device.type!='cpu' or not 0<=target<w.shape[1]:raise ValueError('coordinate/target mismatch')
 a=np.asarray(protected,dtype=np.float32);v=torch.as_tensor(x,dtype=torch.float32).reshape(-1)
 if a.ndim!=2 or a.shape[1]!=w.shape[0] or v.numel()!=w.shape[0] or not torch.isfinite(v).all():raise ValueError('actual fit coordinate mismatch')
 u,s=basis(a);r=v.double()-u@(u.T@v.double());rn=float(r.norm());before,winner,competitor=measure(v,w,target)
 receipt=dict(target=int(target),margin=margin,before=before,previous_winner=winner,competitor=competitor,protected_rank=u.shape[1],residual_norm=rn,fit_norm=float(v.norm()),cap=float(cap))
 if before>=margin:receipt.update(status='already_margin',delta_norm=0.,after=before);return w.clone(),receipt,None
 if rn<=1e-10*max(1.,float(v.norm())):receipt.update(status='unreachable_old_span');return None,receipt,None
 # Exact one-column minimum displacement in protected orthogonal complement.
 needed=margin-before+2e-6;delta=needed*r/(rn*rn);norm=float(delta.norm())
 candidate=w.clone();candidate[:,target]=(w[:,target].double()+delta).float()
 total=norm_delta(candidate,base);after,win,_=measure(v,candidate,target);old=errors(a,w,candidate)
 receipt.update(delta_norm=norm,displacement_from_A=total,after=after,after_winner=win,old_max_logit_drift=old['max_logit_drift'],old_winners_unchanged=old['old_winners']==old['new_winners'])
 if total>cap*(1+1e-8):receipt['status']='budget_refused';return None,receipt,None
 if after<margin or win!=target or old['max_logit_drift']>OLD_TOL or old['old_winners']!=old['new_winners']:
  receipt['status']='represented_margin_or_protection_failed';return None,receipt,None
 receipt['status']='admitted_fit_candidate';return candidate,receipt,(target,delta,u)

def sham_steps(start,steps,base,final,seed):
 rg=np.random.default_rng(seed);w=start.clone();receipts=[]
 for token,delta,u in steps:
  z=torch.from_numpy(rg.normal(size=len(delta)));z-=u@(u.T@z);norm=float(z.norm())
  if norm<=1e-12:raise ValueError('no sham nullspace')
  zd=z*(float(delta.norm())/norm);w[:,token]=(w[:,token].double()+zd).float();receipts.append(float(zd.norm()))
 # Match represented final displacement from A, preserve nullspace equality.
 nr=norm_delta(w,base);target=norm_delta(final,base);factor=target/nr if nr else 0.
 ctrl=scaled(base,w,factor);return ctrl,dict(per_step_norm=receipts,scale=factor,represented_norm=norm_delta(ctrl,base),target_norm=target)

def score_projection(scores,target,margin):
 """Minimum Euclidean score displacement to full-vocab target-margin cone."""
 s=np.asarray(scores,dtype=np.float64)
 if s.ndim!=1 or not 0<=target<len(s) or not np.isfinite(s).all():raise ValueError('full vocabulary scores required')
 idx=np.delete(np.arange(len(s)),target);bounds=np.sort(s[idx]+margin)[::-1]
 t=float(s[target]);total=t
 for k,b in enumerate(bounds,1):
  if b<=t:break
  total+=float(b);t=total/(k+1)
 out=s.copy();out[target]=t;out[idx]=np.minimum(s[idx],t-margin)
 return out-s

def full_margin_step(w,x,protected,target,base,cap,*,margin=MARGIN):
 """Minimal incremental multi-column margin update, exact in real arithmetic.
 For first step W=A, also minimum total displacement from A on this FIT row.
 On subsequent EOS step it is incremental minimum only, not a global joint optimum.
 """
 a=np.asarray(protected,dtype=np.float32);v=torch.as_tensor(x,dtype=torch.float32).reshape(-1);u,_=basis(a);r=v.double()-u@(u.T@v.double());rn=float(r.norm());before,winner,comp=measure(v,w,target)
 receipt=dict(target=int(target),margin=margin,before=before,previous_winner=winner,competitor=comp,protected_rank=u.shape[1],residual_norm=rn,fit_norm=float(v.norm()),cap=float(cap),method='full_vocab_minimum_score_projection')
 if before>=margin:receipt.update(status='already_margin',delta_norm=0.,after=before);return w.clone(),receipt,None
 if rn<=1e-10*max(1.,float(v.norm())):receipt.update(status='unreachable_old_span');return None,receipt,None
 scores=(v@w).detach().cpu().double().numpy();ds=score_projection(scores,target,margin+2e-6);cols=np.flatnonzero(ds!=0);coeff=torch.from_numpy(ds[cols].copy())/(rn*rn);nominal=float(np.linalg.norm(ds)/rn);candidate=w.clone()
 for i in range(0,len(cols),1024):
  ix=cols[i:i+1024].tolist();candidate[:,ix]=(w[:,ix].double()+r[:,None]*coeff[i:i+1024][None,:]).float()
 total=norm_delta(candidate,base);after,win,_=measure(v,candidate,target);old=errors(a,w,candidate)
 receipt.update(active_columns=cols.tolist(),score_delta=ds[cols].tolist(),delta_norm=nominal,displacement_from_A=total,after=after,after_winner=win,old_max_logit_drift=old['max_logit_drift'],old_winners_unchanged=old['old_winners']==old['new_winners'])
 if total>cap*(1+1e-8):receipt['status']='budget_refused';return None,receipt,None
 if after<margin or win!=target or old['max_logit_drift']>OLD_TOL or old['old_winners']!=old['new_winners']:
  receipt['status']='represented_margin_or_protection_failed';return None,receipt,None
 receipt['status']='admitted_fit_candidate';return candidate,receipt,(cols,coeff,r,u)

def full_sham(start,steps,base,final,seed):
 rg=np.random.default_rng(seed);w=start.clone();receipts=[]
 for cols,coeff,r,u in steps:
  z=torch.from_numpy(rg.normal(size=len(r)));z-=u@(u.T@z);norm=float(z.norm())
  if norm<=1e-12:raise ValueError('no sham nullspace')
  z*=float(r.norm())/norm
  for i in range(0,len(cols),1024):
   ix=cols[i:i+1024].tolist();w[:,ix]=(w[:,ix].double()+z[:,None]*coeff[i:i+1024][None,:]).float()
  receipts.append(float(z.norm()*coeff.norm()))
 nr=norm_delta(w,base);target=norm_delta(final,base);factor=target/nr if nr else 0.;ctrl=scaled(base,w,factor)
 return ctrl,dict(per_step_norm=receipts,scale=factor,represented_norm=norm_delta(ctrl,base),target_norm=target)
