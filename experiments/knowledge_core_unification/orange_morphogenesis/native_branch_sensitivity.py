"""M452: measured local dendrite path derivative from actual owner state.

Finite differences use independent copies with one additional unit contact
per branch to represent a known raw branch-current increment. Nothing
changes the actual owner or its production source. Validate the zero copy
against its observed native somatic prediction before using the Jacobian.
"""
from copy import deepcopy
import numpy as np
import torch

def local_branch_response(tree, x, soma, apical, observed_prediction, *, eps=.01, jacobian=True):
    if not 1e-4 <= eps <= .1:raise ValueError('bounded branch current diagnostic')
    x=x.detach().clone();soma=soma.detach().clone();apical=apical.detach().clone()
    if x.ndim==1:x=x.unsqueeze(0)
    if x.shape!=(1,tree.d):raise ValueError('single actual input and prior tree')
    def execute(delta):
        copy=deepcopy(tree)
        k=tree.k
        # The K numerical audit contacts span raw branch current; existing
        # native columns/topology remain exactly unchanged in the copy.
        copy.w_syn=torch.cat((copy.w_syn,torch.eye(k,dtype=copy.w_syn.dtype,device=copy.w_syn.device)),dim=-1)
        copy.mask=torch.cat((copy.mask,torch.arange(k,dtype=copy.mask.dtype,device=copy.mask.device)))
        copy.d+=k;copy._branch_mask_cache=None;copy._branch_mask_key=None
        d=torch.as_tensor(delta,dtype=x.dtype,device=x.device).reshape(1,k)
        out=copy.step(torch.cat((x,d),-1),soma,apical_potential=apical,dt=1.)
        return out.detach(),copy.somatic_prediction().detach(),(copy.plateau>0).detach()
    base,pred,on=execute(np.zeros(tree.k))
    if not torch.allclose(pred,observed_prediction,rtol=1e-6,atol=2e-7):raise ValueError('local zero copy diverges from actual owner response')
    if not jacobian:return base.squeeze(0).cpu().numpy(),None,0
    values=[];changed=0
    for i in range(tree.k):
        d=np.zeros(tree.k);d[i]=eps
        plus,_,on_plus=execute(d);minus,_,on_minus=execute(-d)
        changed+=int(torch.count_nonzero(on_plus!=on_minus))
        values.append(((plus-minus)/(2*eps)).squeeze(0).cpu().numpy())
    J=np.stack(values,axis=-1)
    if not np.isfinite(J).all():raise ValueError('nonfinite native path derivative')
    return base.squeeze(0).cpu().numpy(),J,changed
