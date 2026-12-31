"""M102 cumulative old-source physical drive trust region.

For each branch, decompose proposed local credit into null and row-space
of X_old. Allow maximal nonnegative row-space fraction satisfying all
absolute old-source drive slabs; null update is retained. Final rounded
weights checked against the anchor, no uncaught clipping/projection.
This is strict finite-source geometry, not a held-language guarantee.
"""
import math
import torch
from .branch_subspace_guard import BranchGuard
from .branch_local_credit import train_branch

class BranchTrustRegion(BranchGuard):
    def __init__(self,tree,old_inputs,radius):
        if not math.isfinite(radius) or not 0<=radius<=1.:raise ValueError('bounded old raw drive radius')
        super().__init__(tree,old_inputs);self.radius=float(radius)
    @torch.no_grad()
    def step(self,tree,x,target,*,eta=.005,max_error=2e-6):
        if not torch.equal(tree.mask,self.mask):raise ValueError('changed native mask')
        before=tree.w_syn.clone();loss,_=train_branch(tree,x,target,eta=eta);raw=tree.w_syn-before;tree.w_syn=before
        result=before.clone();accepted=0;worst=0.;fractions=[]
        for k,(ix,m,b) in enumerate(self.parts):
            d=raw[k,ix].double();span=b.T@(b@d) if b.numel() else torch.zeros_like(d);null=d-span
            current=m@(before[k,ix]-self.origin[k,ix]).double()
            # Exact row slab limit given the current anchor displacement.
            slope=m@span;hi=torch.full_like(slope,torch.inf)
            positive=slope>1e-14;negative=slope< -1e-14
            hi[positive]=(self.radius-current[positive])/slope[positive]
            hi[negative]=(-self.radius-current[negative])/slope[negative]
            fraction=float(hi.min().clamp(0,1)) if hi.numel() else 1.
            delta=null+span*fraction;fractions.append(fraction)
            for power in range(10):
                cand=(before[k,ix].double()+delta*.5**power).to(before.dtype)
                err=float((m@(cand-self.origin[k,ix]).double()).abs().max()) if m.shape[0] else 0.
                if bool((cand.abs()<=3.).all()) and err<=self.radius+max_error:
                    result[k,ix]=cand;accepted+=int(torch.count_nonzero(cand!=before[k,ix]));worst=max(worst,err);break
        tree.w_syn=result;self.last_fractions=tuple(fractions)
        return loss,accepted,worst
