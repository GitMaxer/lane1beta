"""M91 disposable full native Flat extension: M sharded physical group
fields, shared unchanged basal cue prefix, warm state preserved exactly.
Actual native group DendriticTree steps, no direct soma or Mesh write.
"""
from copy import deepcopy
import torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite
from .grouped_dendritic_field import GroupedDendrites
class GroupedWidenedDendrite(DendriticTree):
    def __init__(self,stock,rich,*,seed,gain,pretrained=None,groups=4):
        wide=WidenedDendrite(stock,rich,seed=seed,gain=gain,pretrained=pretrained);source=deepcopy(stock)
        source.d=wide.d;source.mask=wide.mask.clone();source.w_syn=wide.w_syn.clone();source._branch_mask_cache=None;source._branch_mask_key=None
        self.__dict__=deepcopy(wide.__dict__);self.microfields=GroupedDendrites(source,groups,preserve_state=True)
        self._sync()
        assert torch.equal(self.branch_v,stock.branch_v) and torch.equal(self.plateau,stock.plateau) and torch.equal(self.bap_time,stock.bap_time)
    def _sync(self):
        for k in ('branch_v','plateau','bap_time','bursts','_last_branch_act','_last_on','_last_somatic_pred','_last_somatic_target','_ca_fraction_last'):
            setattr(self,k,getattr(self.microfields,k))
    def reset_state(self,batch,device=None,dtype=torch.float32):
        if not hasattr(self,'microfields'):return super().reset_state(batch,device=device,dtype=dtype)
        self.microfields.reset_state(batch,device=device,dtype=dtype);self._sync()
    def apply_theta_ca_shift(self,shift):
        x=super().apply_theta_ca_shift(shift)
        for t in self.microfields.groups:t.apply_theta_ca_shift(shift)
        return x
    def advance_idle(self,dt_ms):
        for t in self.microfields.groups:t.advance_idle(dt_ms)
        self._sync();self.theta_ca=self.theta_ca_base
    def step(self,x_in,soma_spikes,apical_potential=None,dt=1.,*,plateau_receipt=None):
        if x_in.shape[-1]!=self.native_d:raise ValueError('unchanged cue width')
        x=x_in.unsqueeze(0) if x_in.ndim==1 else x_in
        norm=torch.linalg.vector_norm(x,dim=-1,keepdim=True);r=self.rich.to(x)*norm*self.gain
        for t in self.microfields.groups:t.theta_ca=self.theta_ca
        s=self.microfields.step(torch.cat((x,r.expand(x.shape[0],-1)),dim=-1),soma_spikes,apical_potential,dt=dt,plateau_receipt=plateau_receipt);self._sync();return s
    def learn(self,*args,**kwargs):raise RuntimeError('frozen disposable group diagnostic')
