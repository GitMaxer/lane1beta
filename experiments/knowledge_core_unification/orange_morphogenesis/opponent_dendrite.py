"""M45 detached opponent-path rich dendrites. Stock basal tree remains intact;
two actual widened physical trees receive signed rich inputs +/-M and produce
opponent conductance. Bounded signed modulation of stock dendritic output
before native column/soma/Mesh, no membrane or Mesh writes, no learning here.
This is a numerical local balance hypothesis, not a biological claim.
"""
from copy import deepcopy
import torch
from ziwago.core.dendrite import DendriticTree
from .widened_dendrite import WidenedDendrite

class OpponentDendrite(DendriticTree):
    def __init__(self,stock,rich,*,seed,gain,pretrained,beta=1.):
        if type(stock)is not DendriticTree or type(beta) not in (int,float) or not 0<beta<=2.:raise ValueError('bounded opponent gain')
        self.__dict__=deepcopy(stock.__dict__);self.beta=float(beta)
        self.plus=WidenedDendrite(stock,rich,seed=seed,gain=gain,pretrained=pretrained);self.minus=WidenedDendrite(stock,-rich,seed=seed,gain=gain,pretrained=pretrained);self.rich_delta=None
    def step(self,x_in,soma_spikes,*args,**kwargs):
        # Stock state and both rich comparator states are actual native tree
        # computations. The only output is the ordinary dendritic conductance.
        base=super().step(x_in,soma_spikes,*args,**kwargs)
        aux={k:v for k,v in kwargs.items() if k!="plateau_receipt"};plus=self.plus.step(x_in,soma_spikes,*args,**aux);minus=self.minus.step(x_in,soma_spikes,*args,**aux)
        self.rich_delta=(plus-minus)*.5
        return (base+self.beta*self.rich_delta).clamp(0.,8.)
    def apply_theta_ca_shift(self,shift):
        out=super().apply_theta_ca_shift(shift)
        if hasattr(self,'plus'):self.plus.apply_theta_ca_shift(shift);self.minus.apply_theta_ca_shift(shift)
        return out
    def reset_state(self,*args,**kwargs):
        super().reset_state(*args,**kwargs)
        if hasattr(self,'plus'):self.plus.reset_state(*args,**kwargs);self.minus.reset_state(*args,**kwargs)
    def advance_idle(self,*args,**kwargs):
        super().advance_idle(*args,**kwargs);self.plus.advance_idle(*args,**kwargs);self.minus.advance_idle(*args,**kwargs)
    def learn(self,*args,**kwargs):raise RuntimeError('opponent detached frozen physical diagnostic')
