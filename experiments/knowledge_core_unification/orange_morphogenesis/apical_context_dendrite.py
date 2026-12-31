"""M82 disposable physical apical context receiver.
Rich M drives separate native dendritic tree (all axes); measured local
membrane voltage modulates existing apical gate of unchanged basal tree.
No direct soma threshold, W/logit or Mesh write. Native apical signal kept.
"""
from copy import deepcopy
import torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite
class ApicalContextDendrite(DendriticTree):
    def __init__(self,stock,rich,*,seed,gain,pretrained=None,voltage_gain=2.):
        if not 0<voltage_gain<=2.:raise ValueError('bounded apical gain')
        wide=WidenedDendrite(stock,rich,seed=seed,gain=gain,pretrained=pretrained)
        self.__dict__=deepcopy(stock.__dict__);self.native_d=stock.d;self.gain=float(gain);self.voltage_gain=float(voltage_gain);self.rich=wide.rich
        self.context=deepcopy(stock);self.context.mask=wide.mask.clone();self.context.w_syn=wide.w_syn.clone();self.context.d=wide.d;self.context._branch_mask_cache=None;self.context._branch_mask_key=None;self.context_initialized=False
        assert torch.equal(self.mask,stock.mask) and torch.equal(self.w_syn,stock.w_syn)
    def step(self,x_in,soma_spikes,apical_potential=None,dt=1.,*,plateau_receipt=None):
        if x_in.shape[-1]!=self.native_d:raise ValueError('preserve native basal cue')
        x=x_in.unsqueeze(0) if x_in.ndim==1 else x_in
        if not self.context_initialized:
            self.context.reset_state(len(x),device=x.device,dtype=x.dtype);self.context_initialized=True
        norm=torch.linalg.vector_norm(x,dim=-1,keepdim=True);r=self.rich.to(x)*norm*self.gain
        self.context.step(torch.cat((torch.zeros_like(x),r.expand(x.shape[0],-1)),dim=-1),soma_spikes,dt=dt)
        # Actual branch voltage, not a feature/logit injected in soma. The
        # additional range is bounded to +/-15mV and original apical input
        # retained. Stock DendriticTree still owns native clamp/shift.
        delta=((self.context.branch_v.mean(-1)+70.)*self.voltage_gain).clamp(-15.,15.)
        ap=delta-70. if apical_potential is None else apical_potential+delta
        return super().step(x_in,soma_spikes,ap,dt=dt,plateau_receipt=plateau_receipt)
    def learn(self,*args,**kwargs):raise RuntimeError('frozen disposable apical diagnostic')
