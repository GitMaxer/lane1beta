"""M457: exact-call local derivative without changing matrix dimensions.

M453's earlier-than-step copy refused one owner. Capture exactly the native
method's input, prior state and actual result; no tolerance relaxation and
no mutation of the actual owner. For derivatives perturb the existing
branch's disjoint-afferent span in an isolated copy, not its topology.
"""
from copy import deepcopy
from functools import wraps
from contextlib import contextmanager
import numpy as np
import torch

@contextmanager
def observe_dendrite_calls(columns):
    trees={id(c.dendrite):i for i,c in enumerate(columns)}
    cls=type(columns[0].dendrite)
    if any(type(c.dendrite)is not cls for c in columns):raise ValueError('uniform actual native tree class')
    original=cls.step;seen={}
    @wraps(original)
    def observed(self,x_in,soma_spikes,apical_potential=None,dt=1.0,*,plateau_receipt=None):
        idx=trees.get(id(self))
        if idx is not None:
            if idx in seen:raise ValueError('multiple local observations per single physical tick')
            prior=deepcopy(self)
            x=x_in.detach().clone();s=soma_spikes.detach().clone()
            ap=None if apical_potential is None else apical_potential.detach().clone()
        result=original(self,x_in,soma_spikes,apical_potential=apical_potential,dt=dt,plateau_receipt=plateau_receipt)
        if idx is not None:
            seen[idx]=(prior,x,s,ap,dt,result.detach().clone(),self.somatic_prediction().detach().clone())
        return result
    cls.step=observed
    try:yield seen
    finally:cls.step=original

def exact_local_response(observation,*,eps=.01,jacobian=True):
    if not 1e-4<=eps<=.1:raise ValueError('bounded branch current diagnostic')
    tree,x,soma,apical,dt,actual,prediction=observation
    if x.ndim==1:x=x.unsqueeze(0)
    if x.shape!=(1,tree.d):raise ValueError('single actual input and prior tree')
    def execute(z):
        copy=deepcopy(tree)
        out=copy.step(z,soma,apical_potential=apical,dt=dt)
        return out.detach(),copy.somatic_prediction().detach(),(copy.plateau>0).detach()
    base,pred,on=execute(x)
    if not torch.equal(base,actual) or not torch.equal(pred,prediction):
        raise ValueError('unmodified same-shape local native zero copy is not bit-exact')
    if not jacobian:return base.squeeze(0).cpu().numpy(),None,0
    mask=torch.arange(tree.k,device=tree.mask.device)[:,None]==tree.mask[None,:]
    W=tree.w_syn*mask.to(tree.w_syn.dtype)
    power=W.square().sum(-1)
    if bool((power<=1e-12).any()):raise ValueError('raw branch lacks input support')
    dirs=W/power[:,None]
    if not torch.allclose(W@dirs.T,torch.eye(tree.k,dtype=W.dtype,device=W.device),rtol=2e-6,atol=2e-6):raise ValueError('branch perturbation not local')
    values=[];changed=0
    for direction in dirs:
        plus,_,on_plus=execute(x+eps*direction);minus,_,on_minus=execute(x-eps*direction)
        changed+=int(torch.count_nonzero(on_plus!=on_minus))
        values.append(((plus-minus)/(2*eps)).squeeze(0).cpu().numpy())
    J=np.stack(values,axis=-1)
    if not np.isfinite(J).all():raise ValueError('nonfinite actual local derivative')
    return base.squeeze(0).cpu().numpy(),J,changed
