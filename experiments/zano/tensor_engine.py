"""Experimental fixed-tick inference reference, not native Flat."""
import torch
from ring_history import RingHistory
from tensor_dynamics import metabolic_step, receptor, availability, traces

class Engine:
    def __init__(self,mesh,diffusion,initial,chemistry=True,metabolism=True):
        if initial.ndim!=2 or initial.shape[1]!=mesh.n or diffusion.n!=mesh.n:
            raise ValueError("geometry")
        self.mesh=mesh
        self.diffusion=diffusion
        self.chemistry=chemistry
        self.metabolism=metabolism
        self.x=initial.detach().clone()
        self.energy=torch.ones_like(initial)
        self.field=torch.zeros_like(initial)
        self.bound=torch.zeros_like(initial)
        self.available=torch.ones_like(initial)
        self.memory=initial.new_zeros((*initial.shape,3))
        self.history=RingHistory(mesh.depth,initial)
        self.history.push(self.x)
        self.now=0
        self.zero=initial.new_zeros(())
        self.tau=initial.new_tensor(20.)
        self.recovery=initial.new_tensor(.01)
        self.cost=initial.new_tensor(.02)
        self.kon=initial.new_tensor(.3)
        self.koff=initial.new_tensor(.2)
        self.desensitize=initial.new_tensor(.1)
        self.taus=initial.new_tensor([5.,50.,500.])

    @torch.no_grad()
    def tick(self,drive):
        if drive.shape!=self.x.shape or drive.dtype!=self.x.dtype or drive.device!=self.x.device:
            raise ValueError("drive geometry")
        incoming=drive+self.history.deliver(self.mesh)
        self.field=self.diffusion.step(.99*self.field+.01*self.x,1)
        self.bound=receptor(self.bound,self.field,self.kon,self.koff,1)
        self.available=availability(self.available,self.bound,self.desensitize,self.recovery,1)
        if self.chemistry:
            incoming=incoming*(1+self.bound*self.available)
        # Sparse transport already supplies the recurrent term.
        energy=self.energy if self.metabolism else torch.ones_like(self.energy)
        target=energy*torch.tanh(incoming).clamp_min(0)
        self.x=torch.lerp(self.x,target,-torch.expm1(-1/self.tau))
        # Metabolic load uses pre-tick activity, recovered from history.
        rate=self.recovery+(self.cost if self.metabolism else self.zero)*self.history.lag(1)
        self.energy=torch.lerp(energy,self.recovery/rate,-torch.expm1(-rate))
        self.memory=traces(self.memory,self.x,self.taus,1)
        self.history.push(self.x)
        self.now+=1
        return self.x.clone()
