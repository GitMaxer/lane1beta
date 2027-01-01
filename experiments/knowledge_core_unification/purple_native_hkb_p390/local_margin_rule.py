"""Detached reference only: a bounded training error adjunct, not a spike.

No direct synapse write, no new event, no logit or cortical state change.
Use only physical pre-reset V and effective threshold from a native receipt.
"""
import torch
MAX_MARGIN_MV=5.0
MAX_ERROR=.05
def local_error_adjunct(v_pre,theta_eff,refr_before,emitted,*,down_mask=None,arm='margin'):
 if arm not in ('margin','sham'):raise ValueError('unknown local margin control')
 if not all(isinstance(t,torch.Tensor)and t.shape==v_pre.shape and t.device==v_pre.device and torch.isfinite(t).all()for t in (v_pre,theta_eff,refr_before,emitted)):raise ValueError('unbound/malformed native comparator receipt')
 if v_pre.ndim!=2 or v_pre.numel()==0 or not v_pre.is_floating_point():raise ValueError('expected actual batch x cell comparator')
 if not torch.all((emitted==0)|(emitted==1)):raise ValueError('nonbinary actual spike receipt')
 if down_mask is not None and (not isinstance(down_mask,torch.Tensor)or down_mask.shape!=v_pre.shape or down_mask.dtype!=torch.bool or down_mask.device!=v_pre.device):raise ValueError('invalid native metabolic mask')
 # No added local task signal on already firing zone. Never teach supra-
 # threshold blocked cells or a metabolic-down cell to force activity.
 if bool(emitted.any()):return torch.zeros_like(v_pre)
 gap=theta_eff-v_pre
 eligible=(refr_before<=0)&(emitted==0)&(gap>=0.)
 if down_mask is not None:eligible&=~down_mask
 margin=((MAX_MARGIN_MV-gap)/MAX_MARGIN_MV).clamp(0.,1.)*eligible*MAX_ERROR
 if arm=='margin':return margin
 # Deterministic rotation over real eligible silent cells per batch;
 # never move a value onto refractory, metabolic-down, or supra cells.
 # Exact number of nonzero values, vector L1, L2, max unchanged.
 sham=torch.zeros_like(margin)
 for i in range(len(margin)):
  idx=torch.nonzero(eligible[i],as_tuple=False).flatten()
  if idx.numel():
   shift=17 % int(idx.numel())
   if idx.numel()>1 and not shift:shift=1
   sham[i,idx]=torch.roll(margin[i,idx],shifts=shift)
 return sham
