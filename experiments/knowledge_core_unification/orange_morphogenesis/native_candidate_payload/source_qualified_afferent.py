"""Optional experimental native receiver for source-qualified rich fields.

This is not installed by any production configuration. A frozen read-only
afferent extends the actual DendriticTree input while leaving the stock
64D router and decoder untouched. Native runtime serialization remains
the ordinary validated ziwago class path; no serializer changes.
"""
from copy import deepcopy
import torch
from ziwago.core.dendrite import DendriticTree

class FrozenSourceAfferent(DendriticTree):
    """Snapshot-compatible frozen basal/apical weights for native tests."""
    def __init__(self,stock,rich,*,seed,gain):
        if type(stock)is not DendriticTree or rich.ndim!=1 or rich.numel() not in (256,512) or not bool(torch.isfinite(rich).all()) or not 0<gain<=2.:raise ValueError('bounded source afferent')
        self.__dict__=deepcopy(stock.__dict__);self.native_d=stock.d;self.gain=float(gain)
        ext=DendriticTree(stock.n,rich.numel(),stock.k,enable_deep_7level=stock.enable_deep_7level,seed=seed)
        self.mask=torch.cat((self.mask,ext.mask.to(self.mask.device)),dim=0)
        self.w_syn=torch.cat((self.w_syn,ext.w_syn.to(self.w_syn)),dim=1);self.d=self.native_d+rich.numel()
        self._branch_mask_cache=None;self._branch_mask_key=None;self.rich=torch.zeros_like(rich).to(self.w_syn)
        self.set_rich(rich)
        assert torch.equal(self.mask[:self.native_d],stock.mask) and torch.equal(self.w_syn[:,:self.native_d],stock.w_syn)
    def set_rich(self,rich,*,absent=False):
        z=torch.as_tensor(rich,dtype=self.w_syn.dtype,device=self.w_syn.device).detach()
        if z.ndim!=1 or z.shape!=self.rich.shape or not bool(torch.isfinite(z).all()):raise ValueError('invalid current rich field')
        n=torch.linalg.vector_norm(z)
        if absent:
            if float(n)>1e-12:raise ValueError('absent requires exact zero field')
            self.rich=torch.zeros_like(z)
        else:
            if float(n)<=1e-12:raise ValueError('nonzero qualified field required')
            self.rich=(z/n).clone()
    def step(self,x_in,soma_spikes,apical_potential=None,dt=1.0,*,plateau_receipt=None):
        if x_in.shape[-1]!=self.native_d:raise ValueError('stock cue width mismatch')
        x=x_in.unsqueeze(0) if x_in.ndim==1 else x_in
        rich=self.rich.to(x)*torch.linalg.vector_norm(x,dim=-1,keepdim=True)*self.gain
        return super().step(torch.cat((x,rich.expand(x.shape[0],-1)),dim=-1),soma_spikes,apical_potential=apical_potential,dt=dt,plateau_receipt=plateau_receipt)
    def learn(self,*args,**kwargs):return 0.
    def learn_apical_gate(self,*args,**kwargs):return 0.
