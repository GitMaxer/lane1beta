"""Experimental fixed-budget physical coordinate chart for two seven-branch
trees. The chart is a real 256D isometric afferent, not a 14D decoder head.
Each distributed coordinate block is read by one native dendritic branch.
All bases share the same mask/weight layout; no learned token or label
identities enter this module. No source authorization or production hook.
"""
import numpy as np
import torch

class PhysicalBranchChart:
    def __init__(self,seed,width=256,branches=14):
        if width not in (256,512) or branches!=14:raise ValueError('two seven-branch physical chart')
        rng=np.random.default_rng(seed)
        groups=np.array_split(rng.permutation(width),branches)
        E=np.zeros((width,branches),dtype=np.float64)
        for k,ix in enumerate(groups):E[ix,k]=rng.choice((-1.,1.),size=len(ix))/np.sqrt(len(ix))
        self.embedding=E;self.width=width;self.branches=branches;self.groups=tuple(tuple(map(int,x)) for x in groups)
        assert np.max(abs(E.T@E-np.eye(branches)))<1e-12
    def encode(self,z):
        z=np.asarray(z,dtype=np.float64)
        if z.shape!=(14,) or not np.isfinite(z).all():raise ValueError('bounded finite physical coordinate chart')
        return self.embedding@z
    @torch.no_grad()
    def configure(self,tree,column,*,norm=1.):
        if (column not in (0,1) or tree.k!=7 or tree.d!=tree.native_d+self.width or
            not np.isfinite(norm) or not 0<norm<=2.):
            raise ValueError('physical branch chart receiver')
        prefix=tree.native_d;old=tree.w_syn[:,:prefix].clone();old_mask=tree.mask[:prefix].clone()
        mask=tree.mask.clone();weights=tree.w_syn.clone();weights[:,prefix:]=0
        # The inactive half has zero extra weights in this column, but
        # retains a declared in-range mask. Each active row has fixed L2 norm.
        for branch in range(7):
            global_branch=7*column+branch
            idx=torch.tensor(self.groups[global_branch],dtype=torch.long,device=mask.device)
            mask[prefix+idx]=branch
            weights[branch,prefix+idx]=torch.as_tensor(self.embedding[self.groups[global_branch],global_branch].copy(),dtype=weights.dtype,device=weights.device)*norm
        if not bool(torch.isfinite(weights).all()) or not bool(torch.equal(weights[:,:prefix],old)) or not bool(torch.equal(mask[:prefix],old_mask)):raise ValueError('chart violates stock afferents')
        tree.mask=mask;tree.w_syn=weights;tree._branch_mask_cache=None;tree._branch_mask_key=None
        return tree
