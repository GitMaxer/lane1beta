"""M79 matched two-source local voltage contrast credit.
Both branch voltages measured from actual local DendriticTree steps,
shared old prefix masked against writes. No neuron/Mesh/output target.
"""
import numpy as np
import torch
from .branch_local_credit import measured_voltage
@torch.no_grad()
def train_pair(tree,xa,xb,ta,tb,*,eta=.005,contrast=0.,prefix=64):
    if xa.shape!=(1,tree.d) or xb.shape!=xa.shape or ta.shape!=(1,tree.k) or tb.shape!=ta.shape or not 0<eta<=.02 or not 0<=contrast<=1 or prefix!=64 or tree.d<=prefix:raise ValueError('bounded two-source teaching')
    if not all(bool(torch.isfinite(v).all()) for v in (xa,xb,ta,tb)):raise ValueError('finite source')
    before=tree.w_syn.clone();fixed=before[:,:prefix].clone();mask=(torch.arange(tree.k,device=xa.device)[:,None]==tree.mask.to(xa.device)[None,:]).to(xa.dtype)
    va=measured_voltage(tree,xa);vb=measured_voltage(tree,xb);norm=60.*(1.-np.exp(-1./10.))
    ea=(ta-va)/norm;eb=(tb-vb)/norm
    ra=xa@(tree.w_syn*mask).T;rb=xb@(tree.w_syn*mask).T
    da=1.-torch.tanh(ra).square() if tree.enable_deep_7level and tree.k>=5 else torch.ones_like(ra)
    db=1.-torch.tanh(rb).square() if tree.enable_deep_7level and tree.k>=5 else torch.ones_like(rb)
    base=.5*((ea*da).T@xa+(eb*db).T@xb)
    # Pair voltage delta error, local eligibility difference. No target
    # class or output score. Preserve the same step count as paired_abs.
    ep=ea-eb
    delta=.5*((ep*da).T@xa-(ep*db).T@xb)
    dw=eta*((1-contrast)*base+contrast*delta)*mask;dw[:,:prefix]=0
    candidate=(before+dw).clamp(-3.,3.);candidate[:,:prefix]=fixed
    if not bool(torch.isfinite(candidate).all()):raise ValueError('nonfinite local pair update')
    tree.w_syn=candidate
    return float((ta-va).square().mean()+(tb-vb).square().mean()),int(torch.count_nonzero(candidate!=before))
