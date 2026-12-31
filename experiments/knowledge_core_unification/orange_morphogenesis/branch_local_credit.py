"""M33 prospective branch-voltage local learning. The only teaching signal is
measured physical dendritic response of an independently exposed sensory tree.
Preserve stock 64D prefix and alpha/cascade, update only masked extra afferents.
No soma/class/output/Mesh targets. Fixed-mask and recoding-aligned sham separate
physical wiring alignment from intrinsic geometry.
"""
from copy import deepcopy
import numpy as np
import torch
from .local_dendritic_intervention import unit,interaction,pin


def physical_input(cue,field,amplitude=12.,*,field_scale=None):return torch.from_numpy((amplitude*interaction(cue,field,field_scale=field_scale)).astype(np.float32))[None,:]

@torch.no_grad()
def measured_voltage(tree,x):
    tree.reset_state(1,device=x.device,dtype=x.dtype);zero=torch.zeros((1,tree.n),dtype=x.dtype,device=x.device)
    tree.step(x,zero);return tree.branch_v.mean(dim=1).detach().clone()

@torch.no_grad()
def train_branch(tree,x,target,*,eta=.005,prefix=64):
    if x.shape!=(1,tree.d) or target.shape!=(1,tree.k) or not bool(torch.isfinite(x).all()) or not bool(torch.isfinite(target).all()) or not 0<eta<=.02 or prefix!=64 or tree.d<=prefix:raise ValueError('bounded affine teaching receipt')
    before=tree.w_syn.clone();fixed=before[:,:prefix].clone();mask=(torch.arange(tree.k,device=x.device)[:,None]==tree.mask.to(x.device)[None,:]).to(x.dtype)
    actual=measured_voltage(tree,x)
    # Native first step voltage V=-70+60*lambda*n_branch. Local normalized
    # voltage error, diagonal tanh eligibility on each actual masked afferent;
    # do not propagate through other branch/soma/Mesh weights.
    lam=1.-np.exp(-1./10.);err=(target-actual)/(60.*lam)
    raw=x@(tree.w_syn*mask).T;eligibility=1.-torch.tanh(raw).square() if tree.enable_deep_7level and tree.k>=5 else torch.ones_like(raw)
    dw=eta*((err*eligibility).T@x)*mask;dw[:,:prefix]=0
    candidate=(before+dw).clamp(-3.,3.);candidate[:,:prefix]=fixed
    if not bool(torch.isfinite(candidate).all()):raise ValueError('nonfinite local update')
    tree.w_syn=candidate
    return float((actual-target).square().mean()),int(torch.count_nonzero(candidate!=before))


def recode_tree(tree,perm,sign,prefix=64):
    """Matched physical-coordinate recoding: x' = x[perm]*sign; receptor
    extra weights and mask transform equally, preserving every raw branch.
    The fixed-mask comparator instead leaves the initial physical wiring alone.
    """
    if prefix!=64 or not np.array_equal(np.sort(perm),np.arange(tree.d-prefix)) or len(sign)!=len(perm) or not np.isin(sign,(-1.,1.)).all():raise ValueError('orthogonal coordinate permutation')
    new=deepcopy(tree);ix=torch.as_tensor(perm,dtype=torch.long,device=tree.w_syn.device);s=torch.as_tensor(sign,dtype=tree.w_syn.dtype,device=tree.w_syn.device)
    new.mask=torch.cat((tree.mask[:prefix],tree.mask[prefix:][ix]));new.w_syn=torch.cat((tree.w_syn[:,:prefix],tree.w_syn[:,prefix:][:,ix]*s),dim=1);new._branch_mask_cache=None;new._branch_mask_key=None
    return new
