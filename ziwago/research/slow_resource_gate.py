"""Research-only bounded causal slow resource modulation of native soma drive."""
from __future__ import annotations
import torch
class SlowResourceGate:
    def __init__(self,width,group=4,decay=.9,strength=0.,shuffle=False):
        if type(width) is not int or type(group) is not int or width<1 or group<1 or width%group or not 0<=decay<1 or not 0<=strength<=2:raise ValueError("invalid slow gate")
        self.width=width;self.group=group;self.decay=decay;self.strength=strength;self.shuffle=shuffle;self.state=torch.zeros(width//group)
    def gain(self,perm):
        if perm.shape!=(self.width,) or perm.dtype!=torch.long or not torch.equal(perm.sort().values,torch.arange(self.width)):raise ValueError("invalid native grouping")
        z=self.state-self.state.mean()
        if self.shuffle:z=z.roll(1)
        f=z.repeat_interleave(self.group);u=(1+self.strength*f).clamp(.75,1.25);v=(1+self.strength*(f+f[perm])*.5).clamp(.75,1.25)
        return torch.cat((u,v))
    def observe(self,depleted):
        if depleted.shape!=(self.width,) or not torch.isfinite(depleted).all() or bool(((depleted<0)|(depleted>1)).any()):raise ValueError("invalid native resource")
        self.state.mul_(self.decay).add_(depleted.reshape(-1,self.group).mean(1),alpha=1-self.decay)
