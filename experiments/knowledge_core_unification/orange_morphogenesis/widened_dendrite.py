"""M31 disposable actual Flat dendrite extension. The ordinary 64D cue enters
stock router and FF unchanged. Only the dendrite sees appended rich M axes,
with stock weights/masks preserved; actual column soma -> native Mesh. No
production hook, decoder manipulation, direct Mesh write, or training here.
"""
from copy import deepcopy
import torch
from ziwago.core.dendrite import DendriticTree

class WidenedDendrite(DendriticTree):
    def __init__(self,stock,rich,*,seed,gain):
        if type(stock)is not DendriticTree or rich.ndim!=1 or rich.numel() not in (256,512) or not bool(torch.isfinite(rich).all()) or not 0<gain<=2.:raise ValueError('bounded physical afferent extension')
        self.__dict__=deepcopy(stock.__dict__);self.native_d=stock.d;self.gain=float(gain)
        n=torch.linalg.vector_norm(rich)
        if float(n)<=1e-12:raise ValueError('qualified nonzero rich field')
        self.rich=rich.detach().to(device=self.w_syn.device,dtype=self.w_syn.dtype).clone()/n
        ext=DendriticTree(stock.n,rich.numel(),stock.k,enable_deep_7level=stock.enable_deep_7level,seed=seed)
        self.mask=torch.cat((self.mask,ext.mask.to(self.mask.device)),dim=0)
        self.w_syn=torch.cat((self.w_syn,ext.w_syn.to(self.w_syn)),dim=1);self.d=self.native_d+rich.numel();self._branch_mask_cache=None;self._branch_mask_key=None
        assert torch.equal(self.mask[:self.native_d],stock.mask) and torch.equal(self.w_syn[:,:self.native_d],stock.w_syn)
    def step(self,x_in,soma_spikes,*args,**kwargs):
        if x_in.shape[-1]!=self.native_d:raise ValueError('stock cue width mismatch')
        x=x_in.unsqueeze(0) if x_in.ndim==1 else x_in
        # Rich axes are NOT projected back to 64; actual branch afferents
        # consume all dimensions and physical conductance flows through native
        # column/neuron/mesh. Norm budget per proposal held constant.
        norm=torch.linalg.vector_norm(x,dim=-1,keepdim=True);r=self.rich.to(x)*norm*self.gain
        return super().step(torch.cat((x,r.expand(x.shape[0],-1)),dim=-1),soma_spikes,*args,**kwargs)
    def learn(self,*args,**kwargs):raise RuntimeError('M31 is frozen-afferent diagnostic only')
