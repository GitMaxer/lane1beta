"""M101 branch-local gradient guard for continual physical learning.

For each fixed native mask, preserve old TRAIN afferent drive X_old w.
Project the proposed local update into null(X_old) independently per
branch. Bounds respected by backtracking; no output, soma or Mesh write.
This is finite old-input protection, not generalization/semantic proof.
"""
import torch
from .branch_local_credit import train_branch

class BranchGuard:
    def __init__(self,tree,old_inputs,*,sham_seed=None):
        if not old_inputs or any(x.shape!=(1,tree.d) or not bool(torch.isfinite(x).all()) for x in old_inputs):raise ValueError('old finite source inputs')
        self.mask=tree.mask.clone();self.origin=tree.w_syn.clone();self.prefix=64;self.x=torch.cat(old_inputs).to(dtype=torch.float64);self.parts=[]
        for k in range(tree.k):
            ix=torch.where((self.mask==k)&(torch.arange(tree.d,device=self.mask.device)>=64))[0]
            m=self.x[:,ix];_,s,vh=torch.linalg.svd(m,full_matrices=False)
            rank=int((s>max(1e-10,float(s.max())*1e-8)).sum()) if s.numel() else 0
            basis=vh[:rank]
            if sham_seed is not None and rank:
                gen=torch.Generator(device=m.device).manual_seed(sham_seed+k)
                basis=torch.linalg.qr(torch.randn((len(ix),rank),generator=gen,dtype=m.dtype,device=m.device),mode='reduced').Q.T
            self.parts.append((ix,m,basis))
        self.sham=sham_seed is not None
    def ranks(self):return [b.shape[0] for _,_,b in self.parts]
    @torch.no_grad()
    def step(self,tree,x,target,*,eta=.005,max_error=2e-6):
        if not torch.equal(tree.mask,self.mask):raise ValueError('changed native mask')
        before=tree.w_syn.clone()
        loss,_=train_branch(tree,x,target,eta=eta);raw=tree.w_syn-before;tree.w_syn=before
        result=before.clone();accepted=0;worst=0.
        for k,(ix,m,b) in enumerate(self.parts):
            d=raw[k,ix].to(dtype=torch.float64)
            if b.numel():d=d-b.T@(b@d)
            for power in range(10):
                cand=(before[k,ix].double()+d*(.5**power)).to(before.dtype)
                err=float((m@(cand-self.origin[k,ix]).double()).abs().max()) if m.shape[0] else 0.
                if bool((cand.abs()<=3.).all()) and (self.sham or err<=max_error):
                    result[k,ix]=cand;accepted+=int(torch.count_nonzero(cand!=before[k,ix]));worst=max(worst,err);break
        tree.w_syn=result
        return loss,accepted,worst
    def drift(self,tree,baseline):
        return max(float((m@(tree.w_syn[k,ix]-baseline[k,ix]).double()).abs().max()) for k,(ix,m,b) in enumerate(self.parts))
