"""M94 source-conditioned bounded physical rich recruitment.
A predicted native branch voltage perturbation bound, no output/mesh
read at query. Inactive groups use actual 64D basal trees.
"""
from copy import deepcopy
import numpy as np
import torch

def bounds(tree,physical,ticks=16):
    out=[]
    for d,x in zip(tree.groups,tree.split(physical)):
        w=d.w_syn[:,64:];rich=x[:,64:]
        if w.numel()==0:out.append(0.);continue
        raw=rich@w.T
        # tanh is 1-Lipschitz componentwise; cascade absolute-weight
        # bound on branch target difference, exp membrane integration.
        if d.enable_deep_7level and d.k>=5:target=raw.abs()@d.w_branch_cascade.abs().T
        else:target=raw.abs()
        v=60.*(1.-np.exp(-ticks/10.))*float(target.max())
        out.append(v)
    return np.asarray(out)
def select(scores,tolerance):
    x=np.asarray(scores,float)
    if x.ndim!=1 or not np.isfinite(x).all() or tolerance<0:return np.ones(len(x),bool)
    return x>tolerance
def prefix_only(d):
    t=deepcopy(d);t.d=64;t.w_syn=d.w_syn[:,:64].clone();t.mask=d.mask[:64].clone();t._branch_mask_cache=None;t._branch_mask_key=None;return t

def execute(receiver,cue,field,active,*,ticks,field_scale):
    tree=receiver.trees[1];old=tree.groups;theta=receiver.theta()
    try:
        tree.groups=[d if yes else prefix_only(d) for d,yes in zip(old,active)]
        assert len(tree.groups)==len(old)==len(active)
        return receiver.episode(cue,field,ticks=ticks,field_scale=field_scale)
    finally:
        tree.groups=old
        assert receiver.theta()==theta
