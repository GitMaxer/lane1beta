"""Experimental four-phase sender of a rich physical source field.
The native 64D cue is untouched. Each local physical step transmits one
disjoint group of the same rich field, with 2x amplitude so its four-step
L2 energy equals the static sender's four-step input energy. Gain <=1
keeps peak rich norm <=2 times cue norm. No output/readout hook.
Not used by production defaults; numeric input validation, not source auth.
"""
import torch
from ziwago.core.dendrite import DendriticTree
from ziwago.cortex.source_qualified_afferent import FrozenSourceAfferent

class PhaseSourceAfferent(FrozenSourceAfferent):
    def __init__(self,stock,rich,*,seed,gain=1.):
        if not 0<gain<=1.:raise ValueError('bounded phase gain')
        super().__init__(stock,rich,seed=seed,gain=gain)
        gen=torch.Generator().manual_seed(seed+9127)
        perm=torch.randperm(rich.numel(),generator=gen);membership=torch.empty(rich.numel(),dtype=torch.long)
        membership[perm]=torch.arange(rich.numel())%4
        self.phase_groups=membership.to(self.w_syn.device);self.phase_cursor=0
    def phase_input(self,x):
        if x.shape[-1]!=self.native_d or type(self.phase_cursor)is not int or not 0<=self.phase_cursor<4 or not 0<self.gain<=1.:raise ValueError('invalid phase receiver')
        group=self.phase_groups
        if group.dtype!=torch.long or group.shape!=self.rich.shape or bool(((group<0)|(group>=4)).any()) or not bool((torch.bincount(group,minlength=4)==group.numel()//4).all()):raise ValueError('invalid phase partition')
        return self.rich.to(x)*(group.to(x.device)==self.phase_cursor).to(x)*torch.linalg.vector_norm(x,dim=-1,keepdim=True)*(2.*self.gain)
    def step(self,x_in,soma_spikes,apical_potential=None,dt=1.0,*,plateau_receipt=None):
        x=x_in.unsqueeze(0) if x_in.ndim==1 else x_in
        rich=self.phase_input(x)
        out=DendriticTree.step(self,torch.cat((x,rich.expand(x.shape[0],-1)),dim=-1),soma_spikes,apical_potential=apical_potential,dt=dt,plateau_receipt=plateau_receipt)
        # Advance only after physical receiver completed. Field changes do
        # not reset the local physiological phase clock.
        self.phase_cursor=(self.phase_cursor+1)%4
        return out
