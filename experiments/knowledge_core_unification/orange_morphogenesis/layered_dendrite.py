"""M112 independent residual afferent growth; native stock path stays exact.

The original 64+256 geometry and normalization are never resized or
renormalized when the new layer is inactive. New qualified residual fields
are additional conductance through actual native DendriticTree.step.
No target/soma/Mesh injection or dynamic state reset. Disposable CPU
diagnostic; not a production topology/serialization hook.
"""
from copy import deepcopy
import torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite
from .branch_local_credit import train_branch

class LayeredDendrite(WidenedDendrite):
    def __init__(self,stock,rich,*,seed,gain,pretrained=None,extra=None,extra_gain=1.,extra_seed=0,extra_pretrained=None):
        super().__init__(stock,rich,seed=seed,gain=gain,pretrained=pretrained)
        if rich.numel()!=256:raise ValueError('stable 256 base field')
        ext=DendriticTree(stock.n,256,stock.k,enable_deep_7level=stock.enable_deep_7level,seed=extra_seed)
        self.extra_mask=ext.mask.to(self.mask.device).clone();self.extra_w=torch.zeros((self.k,256),dtype=self.w_syn.dtype,device=self.w_syn.device)
        if extra_pretrained is not None:
            mask,w=extra_pretrained
            if (mask.shape!=(256,) or mask.dtype!=torch.long or w.shape!=(self.k,256) or not w.is_floating_point() or not bool(torch.isfinite(w).all()) or bool((mask<0).any()) or bool((mask>=self.k).any())):raise ValueError('validated extra layer')
            mask=mask.to(self.mask.device);w=w.to(self.w_syn)
            if bool((w.abs()>3).any()) or bool((w*(torch.arange(self.k,device=mask.device)[:,None]!=mask[None,:])).abs().max()>0):raise ValueError('bounded masked residual weights')
            self.extra_mask=mask.clone();self.extra_w=w.clone()
        self.select_extra(extra,extra_gain)
    def select_extra(self,extra,gain=1.):
        if not 0<gain<=2.:raise ValueError('bounded residual gain')
        if extra is None:self.extra=None
        else:
            if extra.ndim!=1 or extra.numel()!=256 or not bool(torch.isfinite(extra).all()):raise ValueError('finite qualified residual')
            x=extra.detach().to(self.w_syn).clone();n=torch.linalg.vector_norm(x)
            self.extra=None if float(n)<=1e-12 else x/n
        self.extra_gain=float(gain)
    def step(self,x_in,soma_spikes,*args,**kwargs):
        # Exact narrow execution for no residual, not padded 576 GEMM.
        if self.extra is None:return super().step(x_in,soma_spikes,*args,**kwargs)
        if x_in.shape[-1]!=self.native_d:raise ValueError('stock cue width mismatch')
        x=x_in.unsqueeze(0) if x_in.ndim==1 else x_in;norm=torch.linalg.vector_norm(x,dim=-1,keepdim=True)
        a=self.rich.to(x)*norm*self.gain;b=self.extra.to(x)*norm*self.extra_gain
        prior=(self.d,self.mask,self.w_syn,self._branch_mask_cache,self._branch_mask_key)
        try:
            self.d=prior[0]+256;self.mask=torch.cat((prior[1],self.extra_mask));self.w_syn=torch.cat((prior[2],self.extra_w),dim=1);self._branch_mask_cache=None;self._branch_mask_key=None
            return DendriticTree.step(self,torch.cat((x,a,b),dim=-1),soma_spikes,*args,**kwargs)
        finally:self.d,self.mask,self.w_syn,self._branch_mask_cache,self._branch_mask_key=prior

def grow_native(tree,seed):
    """Warm native 320 owner -> diagnostic 576 copy, zero extra weights."""
    if type(tree)is not DendriticTree or tree.d!=320:raise ValueError('stable 320 input native tree')
    t=deepcopy(tree);ext=DendriticTree(t.n,256,t.k,enable_deep_7level=t.enable_deep_7level,seed=seed)
    t.mask=torch.cat((t.mask,ext.mask.to(t.mask.device)));t.w_syn=torch.cat((t.w_syn,torch.zeros_like(ext.w_syn).to(t.w_syn)),dim=1);t.d=576;t._branch_mask_cache=None;t._branch_mask_key=None
    return t

@torch.no_grad()
def train_extra(tree,x,target,*,eta=.005):
    if tree.d!=576:raise ValueError('extra layer required')
    prefix=tree.w_syn[:,:320].clone()
    loss,_=train_branch(tree,x,target,eta=eta)
    tree.w_syn[:,:320]=prefix
    return loss
